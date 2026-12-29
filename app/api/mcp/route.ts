// Stateless Streamable HTTP MCP server for TorchDoctor Studio at /api/mcp.
// Each POST creates an isolated McpServer + WebStandardStreamableHTTPServerTransport (no session state),
// enforces 60 req/min IP rate-limiting and a 16 KB body cap, validates every tool result against chatPolicy,
// and deduplicates mutating calls via AI Connect's IDEMPOTENCY_KEY_META (_meta['app.tensorpass/idempotencyKey']).

import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import {
  WebStandardStreamableHTTPServerTransport,
} from '@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js';
import { IDEMPOTENCY_KEY_META } from '@tensorpass/aiconnect/approval-token';
import { checkToolResult } from '@tensorpass/aiconnect/guards';
import { z } from 'zod';
import { chatPolicy } from '../../../lib/chatPolicy.mjs';
import {
  estimateVram,
  getRuleById,
  getSampleBySlug,
  listDiagnosticRules,
  PRECISIONS,
  RULE_DOMAINS,
  SAMPLE_SLUGS,
  saveTriageReport,
  scanPythonCode,
  SEVERITIES,
  WORKLOAD_MODES,
} from '../../../lib/diagnostics.ts';
import { createRateLimit, tooManyRequests, visitorAddress } from '../../../lib/rateLimit.mjs';

const MAX_BODY_BYTES = 16_384;
const READ_ONLY = { readOnlyHint: true, openWorldHint: false };
const WRITE_ACTION = {
  readOnlyHint: false,
  destructiveHint: false,
  idempotentHint: false,
  openWorldHint: false,
};

const rateLimit = createRateLimit({ limit: 60, windowMs: 60_000 });

const text = (value: string, isError = false) => ({
  content: [{ type: 'text' as const, text: value }],
  isError,
});

const checked = (value: string) => (checkToolResult(value, chatPolicy).ok
  ? text(value)
  : text('This result is not available.', true));

export function buildTorchDoctorServer(): McpServer {
  const server = new McpServer({ name: 'torchdoctor-studio', version: '0.1.0' });

  server.registerTool('list_rules', {
    title: 'List diagnostic rules',
    description: 'List TorchDoctor PyTorch, mixed-precision, data-leakage, and ML-security diagnostic rules. '
      + 'Send only the filters the visitor named; if [] is returned, relax a filter and try again.',
    inputSchema: {
      category: z.enum(RULE_DOMAINS).optional().describe(
        'Diagnostic category: autograd, mixed_precision, data_leakage, or ml_security. Omit for all categories.',
      ),
      severity: z.enum(SEVERITIES).optional().describe(
        'Rule severity level: critical or high. Omit to include every severity.',
      ),
    },
    annotations: READ_ONLY,
  }, async ({ category, severity }) => {
    const rules = listDiagnosticRules({ category, severity }).map((r) => ({
      id: r.id,
      severity: r.severity,
      domain: r.domain,
      title: r.title,
      autoFixable: r.autoFixable,
    }));
    return checked(JSON.stringify(rules));
  });

  server.registerTool('scan_code', {
    title: 'Scan PyTorch or ML code',
    description: 'Scan Python, PyTorch, LLM training, or scikit-learn code (or a named preset sample) for silent '
      + 'autograd leaks, FP16 mask overflows, holdout data leakage, and unsafe torch.load Pickle RCE.',
    inputSchema: {
      code: z.string().max(12_000).optional().describe(
        'Raw Python or PyTorch source code to analyze (up to 12,000 characters). Omit when sampleSlug is provided.',
      ),
      sampleSlug: z.enum(SAMPLE_SLUGS).optional().describe(
        'Optional built-in buggy preset to scan: fp16-mla-attention, checkpoint-loader-rce, or sklearn-holdout-leakage.',
      ),
    },
    annotations: READ_ONLY,
  }, async ({ code, sampleSlug }) => {
    const source = code?.trim() ? code : (sampleSlug ? getSampleBySlug(sampleSlug)?.code : undefined);
    if (!source || !source.trim()) {
      return text('Provide either sampleSlug or non-empty Python code to scan.', true);
    }
    return checked(JSON.stringify(scanPythonCode(source)));
  });

  server.registerTool('explain_rule', {
    title: 'Explain diagnostic rule',
    description: 'Return full root-cause engineering details, runtime failure symptom, and safe refactoring pattern '
      + 'for one TorchDoctor rule identifier (TD001 through TD012).',
    inputSchema: {
      ruleId: z.string().max(16).describe(
        'TorchDoctor rule identifier between TD001 and TD012, such as TD008 or TD011.',
      ),
    },
    annotations: READ_ONLY,
  }, async ({ ruleId }) => {
    const rule = getRuleById(ruleId);
    if (!rule) {
      return text(`Unknown rule identifier "${ruleId.slice(0, 16)}". Valid rules are TD001 through TD012.`, true);
    }
    return checked(JSON.stringify(rule));
  });

  server.registerTool('estimate_vram', {
    title: 'Estimate LLM GPU VRAM',
    description: 'Estimate GPU VRAM breakdown (weights, gradients, AdamW states, standard KV-cache vs MLA compressed '
      + 'latent cache, and recommended GPU tier) for LLM training, LoRA fine-tuning, or inference.',
    inputSchema: {
      paramsBillions: z.number().min(0.1).max(1000).describe(
        'Model parameter count in billions (for example 7 for a 7B model, up to 1000).',
      ),
      precision: z.enum(PRECISIONS).describe(
        'Weight/compute precision: bf16, fp16, fp8, or int4.',
      ),
      mode: z.enum(WORKLOAD_MODES).describe(
        'Execution workload: training_adamw, lora_finetune, or inference.',
      ),
      batchSize: z.number().int().min(1).max(512).default(1).describe(
        'Per-GPU micro-batch size (1 to 512).',
      ),
      seqLen: z.number().int().min(128).max(131_072).default(4096).describe(
        'Context sequence length in tokens (128 to 131072).',
      ),
    },
    annotations: READ_ONLY,
  }, async ({ paramsBillions, precision, mode, batchSize, seqLen }) => {
    const estimate = estimateVram({ paramsBillions, precision, mode, batchSize, seqLen });
    return checked(JSON.stringify(estimate));
  });

  server.registerTool('save_report', {
    title: 'Save triage report',
    description: 'Record a verified ML diagnostic triage report with its matched rule IDs. Call this tool only when '
      + 'the visitor explicitly asks to save or file a triage report.',
    inputSchema: {
      title: z.string().min(3).max(100).describe(
        'Short summary title for the saved diagnostic report (3 to 100 characters).',
      ),
      ruleIds: z.array(z.string().max(16)).max(12).describe(
        'Matched TorchDoctor rule IDs included in the report (at most 12 IDs, e.g. ["TD008", "TD011"]).',
      ),
      severity: z.enum(SEVERITIES).describe(
        'Highest severity present in the triage report: critical or high.',
      ),
    },
    annotations: WRITE_ACTION,
  }, async ({ title, ruleIds, severity }, extra) => {
    const idempotencyKey = typeof extra._meta?.[IDEMPOTENCY_KEY_META] === 'string'
      ? String(extra._meta[IDEMPOTENCY_KEY_META])
      : undefined;
    const saved = saveTriageReport({ title, ruleIds, severity }, idempotencyKey);
    return checked(JSON.stringify(saved));
  });

  return server;
}

export async function POST(request: Request): Promise<Response> {
  const allowed = rateLimit(visitorAddress(request.headers, 'x-real-ip'));
  if (!allowed.ok) {
    return tooManyRequests(allowed.retryAfterSeconds);
  }
  const transport = new WebStandardStreamableHTTPServerTransport({
    sessionIdGenerator: undefined,
    maxRequestBodySize: MAX_BODY_BYTES,
  });
  await buildTorchDoctorServer().connect(transport);
  return transport.handleRequest(request);
}

function methodNotAllowed(): Response {
  return Response.json({ error: 'Method not allowed' }, { status: 405, headers: { Allow: 'POST' } });
}

export const GET = methodNotAllowed;
export const DELETE = methodNotAllowed;

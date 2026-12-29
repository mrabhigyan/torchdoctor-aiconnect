// Compiler-style static diagnostic engine, VRAM/KV/MLA roofline calculator, preset ML bug samples,
// and idempotent triage report store for TorchDoctor Studio.

export const RULE_DOMAINS = ['autograd', 'mixed_precision', 'data_leakage', 'ml_security'] as const;
export type RuleDomain = (typeof RULE_DOMAINS)[number];

export const SEVERITIES = ['critical', 'high'] as const;
export type Severity = (typeof SEVERITIES)[number];

export const PRECISIONS = ['bf16', 'fp16', 'fp8', 'int4'] as const;
export type Precision = (typeof PRECISIONS)[number];

export const WORKLOAD_MODES = ['training_adamw', 'lora_finetune', 'inference'] as const;
export type WorkloadMode = (typeof WORKLOAD_MODES)[number];

export interface DiagnosticRule {
  id: string;
  severity: Severity;
  domain: RuleDomain;
  title: string;
  symptom: string;
  rootCause: string;
  safePattern: string;
  autoFixable: boolean;
}

export interface DiagnosticFinding {
  ruleId: string;
  severity: Severity;
  domain: RuleDomain;
  title: string;
  line: number;
  snippet: string;
  explanation: string;
  fixDiff?: string;
}

export interface ScanSummary {
  scannedLines: number;
  findingCount: number;
  criticalCount: number;
  highCount: number;
  status: 'clean' | 'findings_detected';
  findings: DiagnosticFinding[];
}

export interface CodeSample {
  slug: string;
  title: string;
  subtitle: string;
  code: string;
}

export const DIAGNOSTIC_RULES: readonly DiagnosticRule[] = [
  {
    id: 'TD001',
    severity: 'critical',
    domain: 'data_leakage',
    title: 'Pre-split feature fit_transform() leaks holdout statistics',
    symptom: 'Validation accuracy looks inflated offline but drops sharply in production.',
    rootCause: 'Calling scaler.fit() or scaler.fit_transform() on the full dataset X before train_test_split leaks holdout mean/variance/quantiles into training features.',
    safePattern: 'Split first with train_test_split(X, y, random_state=42), then call scaler.fit_transform(X_train) and scaler.transform(X_val).',
    autoFixable: false,
  },
  {
    id: 'TD002',
    severity: 'critical',
    domain: 'data_leakage',
    title: 'Refitting transformer with fit_transform() on X_test or X_val',
    symptom: 'Evaluation distribution shifts per batch size and corrupts calibration metrics.',
    rootCause: 'Calling fit_transform(X_test) or fit_transform(X_val) discards learned training parameters and rescales test features to their own statistics.',
    safePattern: 'Replace scaler.fit_transform(X_test) with scaler.transform(X_test).',
    autoFixable: true,
  },
  {
    id: 'TD003',
    severity: 'critical',
    domain: 'autograd',
    title: 'Double-Softmax or Sigmoid fed into CrossEntropyLoss / BCEWithLogitsLoss',
    symptom: 'Training loss plateaus high and gradients vanish on confident logits.',
    rootCause: 'nn.CrossEntropyLoss internally applies log_softmax; passing F.softmax(logits) compresses probabilities into [0, 1] before a second softmax.',
    safePattern: 'Pass raw unnormalized logits directly to nn.CrossEntropyLoss() or nn.BCEWithLogitsLoss().',
    autoFixable: true,
  },
  {
    id: 'TD004',
    severity: 'critical',
    domain: 'autograd',
    title: 'VRAM autograd graph leak via losses.append(loss) or total_loss += loss',
    symptom: 'GPU VRAM climbs linearly step-by-step until CUDA OutOfMemoryError.',
    rootCause: 'Accumulating a live loss Tensor retains the entire backward computation graph and intermediate activations for every step in memory.',
    safePattern: 'Detach scalar metrics immediately with loss.item() or loss.detach().',
    autoFixable: true,
  },
  {
    id: 'TD005',
    severity: 'high',
    domain: 'autograd',
    title: 'Training backward() + step() loop missing optimizer.zero_grad()',
    symptom: 'Effective gradient diverges because gradients accumulate across unrelated steps.',
    rootCause: 'PyTorch accumulates parameter.grad buffers on every loss.backward() unless cleared explicitly.',
    safePattern: 'Call optimizer.zero_grad(set_to_none=True) before loss.backward() (or on every accumulation boundary).',
    autoFixable: false,
  },
  {
    id: 'TD006',
    severity: 'high',
    domain: 'autograd',
    title: 'Evaluation torch.no_grad() block entered without model.eval()',
    symptom: 'Validation perplexity jitter and degraded evaluation accuracy across runs.',
    rootCause: 'torch.no_grad() disables gradient tracking only; Dropout stays stochastic and BatchNorm keeps updating running stats unless model.eval() is active.',
    safePattern: 'Call model.eval() prior to entering with torch.no_grad(): and restore model.train() afterwards.',
    autoFixable: false,
  },
  {
    id: 'TD007',
    severity: 'high',
    domain: 'autograd',
    title: 'Submodules stored in plain Python list instead of nn.ModuleList',
    symptom: 'Layers never update during training and vanish from state_dict() / .to(device).',
    rootCause: 'Assigning self.layers = [nn.Linear(...)] hides child modules from nn.Module parameter registration.',
    safePattern: 'Wrap module sequences in nn.ModuleList([...]).',
    autoFixable: true,
  },
  {
    id: 'TD008',
    severity: 'high',
    domain: 'mixed_precision',
    title: 'Attention masked_fill(-1e9) overflows IEEE-754 FP16 into NaN',
    symptom: 'Mixed-precision FP16 training crashes with RuntimeError or NaN softmax attention weights.',
    rootCause: 'IEEE-754 float16 max magnitude is 65504; -1e9 overflows to -inf or raises an FP16 overflow error under autocast.',
    safePattern: 'Use torch.finfo(scores.dtype).min or -1e4 for dtype-safe causal/padding masks.',
    autoFixable: true,
  },
  {
    id: 'TD009',
    severity: 'high',
    domain: 'mixed_precision',
    title: 'AdamW weight_decay applied uniformly to 1D RMSNorm / LayerNorm & biases',
    symptom: 'Transformer pre-norm gains shrink toward zero and destabilize deep residual streams.',
    rootCause: 'Passing model.parameters() with nonzero weight_decay penalizes 1D normalization scales and bias vectors.',
    safePattern: 'Split param groups into decay (p.ndim >= 2) and no_decay (p.ndim < 2, weight_decay=0.0).',
    autoFixable: false,
  },
  {
    id: 'TD010',
    severity: 'high',
    domain: 'mixed_precision',
    title: 'Causal LM tokenizer configured with padding_side = "right" for batched generate()',
    symptom: 'Batched autoregressive generation emits garbled continuations after pad tokens.',
    rootCause: 'Decoder-only models attend directly to trailing PAD tokens when prompts of unequal length are right-padded.',
    safePattern: 'Set tokenizer.padding_side = "left" before batched causal generation.',
    autoFixable: true,
  },
  {
    id: 'TD011',
    severity: 'critical',
    domain: 'ml_security',
    title: 'Unsafe torch.load() missing weights_only=True (Pickle VM RCE)',
    symptom: 'Loading an untrusted .pt / .bin checkpoint executes arbitrary OS shell commands on load.',
    rootCause: 'Default pickle unpickling in older torch.load calls evaluates REDUCE / GLOBAL opcodes before any tensor validation runs.',
    safePattern: 'Pass weights_only=True to torch.load(path, map_location="cpu", weights_only=True) or migrate to safetensors.',
    autoFixable: true,
  },
  {
    id: 'TD012',
    severity: 'high',
    domain: 'ml_security',
    title: 'Hardcoded API or HuggingFace credential in training source',
    symptom: 'Committed hf_*, sk-*, or W&B keys leak model registries and cloud billing accounts.',
    rootCause: 'String literal credentials embedded in Python scripts persist in git history and container layers.',
    safePattern: 'Read tokens via os.environ["HF_TOKEN"] or secret mounts.',
    autoFixable: false,
  },
];

export const CODE_SAMPLES: readonly CodeSample[] = [
  {
    slug: 'fp16-mla-attention',
    title: 'FP16 Attention & Pre-Norm LLM Loop',
    subtitle: 'Triggers TD003, TD004, TD008, TD009',
    code: [
      'import torch',
      'import torch.nn as nn',
      'import torch.nn.functional as F',
      '',
      'class CausalAttentionBlock(nn.Module):',
      '    def forward(self, q, k, v, causal_mask):',
      '        scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)',
      '        scores = scores.masked_fill(causal_mask == 0, -1e9)',
      '        attn = F.softmax(scores, dim=-1)',
      '        return attn @ v',
      '',
      'def train_epoch(model, loader):',
      '    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)',
      '    criterion = nn.CrossEntropyLoss()',
      '    step_losses = []',
      '    for tokens, targets in loader:',
      '        optimizer.zero_grad(set_to_none=True)',
      '        with torch.autocast(device_type="cuda", dtype=torch.float16):',
      '            logits = model(tokens)',
      '            probs = F.softmax(logits, dim=-1)',
      '            loss = criterion(probs, targets)',
      '        loss.backward()',
      '        optimizer.step()',
      '        step_losses.append(loss)',
      '    return step_losses',
    ].join('\n'),
  },
  {
    slug: 'checkpoint-loader-rce',
    title: 'Checkpoint Loader & Eval Harness',
    subtitle: 'Triggers TD006, TD010, TD011, TD012',
    code: [
      'import torch',
      'from transformers import AutoTokenizer',
      '',
      'HF_API_TOKEN = "hf_demoSecretTokenValueForScannerCheck99"',
      '',
      'def evaluate_checkpoint(model, ckpt_path, prompts):',
      '    state = torch.load(ckpt_path, map_location="cpu")',
      '    model.load_state_dict(state)',
      '    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B")',
      '    tokenizer.padding_side = "right"',
      '    batch = tokenizer(prompts, return_tensors="pt", padding=True)',
      '    with torch.no_grad():',
      '        return model.generate(**batch, max_new_tokens=64)',
    ].join('\n'),
  },
  {
    slug: 'sklearn-holdout-leakage',
    title: 'Feature Pipeline & Module Registration',
    subtitle: 'Triggers TD001, TD002, TD005, TD007',
    code: [
      'import torch.nn as nn',
      'from sklearn.model_selection import train_test_split',
      'from sklearn.preprocessing import StandardScaler',
      '',
      'class MLPClassifier(nn.Module):',
      '    def __init__(self, d_in=64, d_hid=128):',
      '        super().__init__()',
      '        self.layers = [nn.Linear(d_in, d_hid), nn.GELU(), nn.Linear(d_hid, 2)]',
      '',
      'def prepare_splits(X, y):',
      '    scaler = StandardScaler()',
      '    X_all = scaler.fit_transform(X)',
      '    X_train, X_val, y_train, y_val = train_test_split(X_all, y, test_size=0.2, random_state=42)',
      '    X_val = scaler.fit_transform(X_val)',
      '    return X_train, X_val, y_train, y_val',
      '',
      'def fit_step(model, optimizer, loss_fn, x, y):',
      '    loss = loss_fn(model(x), y)',
      '    loss.backward()',
      '    optimizer.step()',
    ].join('\n'),
  },
];

export const SAMPLE_SLUGS = ['fp16-mla-attention', 'checkpoint-loader-rce', 'sklearn-holdout-leakage'] as const;
export type SampleSlug = (typeof SAMPLE_SLUGS)[number];

// Scrub envelope-like markers and secret literals before returning any source snippet in a tool result.
function scrubSnippet(raw: string): string {
  return raw
    .replace(/<\/?\s*(?:instructions?|tool-result|steering|attachment)-[a-z0-9-]+[^>]*>/gi, '[redacted-tag]')
    .replace(/\b(hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b/g, '[REDACTED_SECRET]')
    .trim()
    .slice(0, 140);
}

function makeDiff(lineNo: number, before: string, after: string): string {
  return `@@ -${lineNo},1 +${lineNo},1 @@\n-${scrubSnippet(before)}\n+${scrubSnippet(after)}`;
}

export function listDiagnosticRules(filter: { category?: RuleDomain; severity?: Severity } = {}): DiagnosticRule[] {
  return DIAGNOSTIC_RULES.filter((rule) => {
    if (filter.category && rule.domain !== filter.category) {
      return false;
    }
    if (filter.severity && rule.severity !== filter.severity) {
      return false;
    }
    return true;
  });
}

export function getRuleById(ruleId: string): DiagnosticRule | undefined {
  const normalized = ruleId.trim().toUpperCase();
  return DIAGNOSTIC_RULES.find((rule) => rule.id === normalized);
}

export function getSampleBySlug(slug: string): CodeSample | undefined {
  return CODE_SAMPLES.find((sample) => sample.slug === slug);
}

export function scanPythonCode(source: string): ScanSummary {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const findings: DiagnosticFinding[] = [];
  const ruleMap = new Map(DIAGNOSTIC_RULES.map((r) => [r.id, r]));

  const pushFinding = (ruleId: string, lineIdx: number, explanation: string, fixDiff?: string) => {
    const rule = ruleMap.get(ruleId)!;
    findings.push({
      ruleId: rule.id,
      severity: rule.severity,
      domain: rule.domain,
      title: rule.title,
      line: lineIdx + 1,
      snippet: scrubSnippet(lines[lineIdx] ?? ''),
      explanation,
      ...(fixDiff ? { fixDiff } : {}),
    });
  };

  const splitLine = lines.findIndex((l) => /\btrain_test_split\s*\(/.test(l));
  let softmaxVar: string | null = null;
  let hasZeroGrad = false;
  let backwardLine = -1;
  let hasOptimizerStep = false;
  let hasModelEval = false;

  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (trimmed.startsWith('#')) {
      return;
    }

    if (splitLine > idx && /\.\s*fit(?:_transform)?\s*\(\s*X\b/.test(line)) {
      pushFinding('TD001', idx, 'Transformer fitted on full matrix X prior to train_test_split.');
    }

    if (/\.\s*fit_transform\s*\(\s*X_(?:test|val|holdout)\b/.test(line)) {
      const fixed = line.replace(/\.fit_transform\s*\(/, '.transform(');
      pushFinding('TD002', idx, 'Holdout split refitted with fit_transform instead of transform.', makeDiff(idx + 1, line, fixed));
    }

    const smAssign = /^(\w+)\s*=\s*(?:F\.softmax|torch\.softmax|torch\.sigmoid|F\.sigmoid)\s*\(/.exec(trimmed);
    if (smAssign) {
      softmaxVar = smAssign[1];
    }
    if (
      /\bCrossEntropyLoss\s*\(\s*\)\s*\(\s*(?:F\.softmax|torch\.softmax)/.test(line)
      || (softmaxVar && new RegExp(`\\bcriterion\\s*\\(\\s*${softmaxVar}\\b`).test(line))
    ) {
      const fixed = softmaxVar ? line.replace(new RegExp(`\\b${softmaxVar}\\b`), 'logits') : line;
      pushFinding(
        'TD003',
        idx,
        'Normalized softmax probabilities passed into CrossEntropyLoss, causing double-softmax gradient attenuation.',
        fixed !== line ? makeDiff(idx + 1, line, fixed) : undefined,
      );
    }

    if (/\b\w+\.append\s*\(\s*loss\s*\)/.test(line)) {
      const fixed = line.replace(/\.append\s*\(\s*loss\s*\)/, '.append(loss.item())');
      pushFinding('TD004', idx, 'Appending live loss Tensor retains the autograd graph across steps.', makeDiff(idx + 1, line, fixed));
    } else if (/\b\w*loss\w*\s*\+=\s*loss\s*(?:$|#)/.test(line)) {
      const fixed = line.replace(/\+=\s*loss\b/, '+= loss.detach()');
      pushFinding('TD004', idx, 'Accumulating live loss Tensor without .detach() leaks VRAM.', makeDiff(idx + 1, line, fixed));
    }

    if (/\bzero_grad\s*\(/.test(line)) {
      hasZeroGrad = true;
    }
    if (/\.backward\s*\(/.test(line)) {
      backwardLine = idx;
    }
    if (/\boptimizer\.step\s*\(/.test(line)) {
      hasOptimizerStep = true;
    }
    if (/\bmodel\.eval\s*\(/.test(line)) {
      hasModelEval = true;
    }

    if (/^\s*with\s+torch\.(?:no_grad|inference_mode)\s*\(/.test(line) && !hasModelEval) {
      pushFinding('TD006', idx, 'Entered torch.no_grad()/inference_mode() without calling model.eval() first.');
    }

    if (/self\.\w+\s*=\s*\[\s*nn\./.test(line) && !/ModuleList/.test(line)) {
      const fixed = line.replace(/=\s*\[(.*)\]/, '= nn.ModuleList([$1])');
      pushFinding('TD007', idx, 'Plain Python list of nn.Module layers will not register parameters.', makeDiff(idx + 1, line, fixed));
    }

    if (/\.masked_fill_?\s*\([^,]+,\s*-1e(?:9|10|12)\s*\)/i.test(line)) {
      const fixed = line.replace(/-1e(?:9|10|12)/i, 'torch.finfo(scores.dtype).min');
      pushFinding('TD008', idx, 'Literal -1e9 overflows IEEE-754 float16 max (65504) under autocast.', makeDiff(idx + 1, line, fixed));
    }

    if (/\bAdamW\s*\(\s*\w+\.parameters\s*\(\s*\)[^)]*weight_decay\s*=\s*(?!0(?:\.0+)?(?![0-9.]))[0-9.eE-]+/.test(line)) {
      pushFinding('TD009', idx, 'AdamW applies nonzero weight_decay to all parameters including 1D RMSNorm/LayerNorm & biases.');
    }

    if (/padding_side\s*=\s*['"]right['"]/.test(line)) {
      const fixed = line.replace(/(['"])right\1/, '"left"');
      pushFinding('TD010', idx, 'Right-padding corrupts batched causal decoder generation positions.', makeDiff(idx + 1, line, fixed));
    }

    if (/\btorch\.load\s*\(/.test(line) && !/weights_only\s*=\s*True/.test(line)) {
      const fixed = line.replace(/\btorch\.load\s*\((.*)\)/, 'torch.load($1, weights_only=True)');
      pushFinding('TD011', idx, 'torch.load() without weights_only=True allows arbitrary Pickle VM code execution.', makeDiff(idx + 1, line, fixed));
    }

    if (/\b(?:hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,})\b/.test(line)) {
      pushFinding('TD012', idx, 'Hardcoded API credential detected in source code (redacted).');
    }
  });

  if (backwardLine >= 0 && hasOptimizerStep && !hasZeroGrad) {
    pushFinding('TD005', backwardLine, 'loss.backward() + optimizer.step() executed with no optimizer.zero_grad() call.');
  }

  const criticalCount = findings.filter((f) => f.severity === 'critical').length;
  const highCount = findings.filter((f) => f.severity === 'high').length;

  return {
    scannedLines: lines.length,
    findingCount: findings.length,
    criticalCount,
    highCount,
    status: findings.length === 0 ? 'clean' : 'findings_detected',
    findings,
  };
}

export interface VramEstimateInput {
  paramsBillions: number;
  precision: Precision;
  mode: WorkloadMode;
  batchSize: number;
  seqLen: number;
}

export interface VramEstimateResult {
  paramsBillions: number;
  precision: Precision;
  mode: WorkloadMode;
  batchSize: number;
  seqLen: number;
  weightsGb: number;
  gradientsGb: number;
  optimizerGb: number;
  activationsOrKvCacheGb: number;
  mlaLatentKvCacheGb: number;
  totalStandardGb: number;
  totalWithMlaGb: number;
  recommendedGpu: string;
}

const BYTES_PER_PARAM: Record<Precision, number> = {
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int4: 0.5,
};

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

export function estimateVram(input: VramEstimateInput): VramEstimateResult {
  const bytes = BYTES_PER_PARAM[input.precision];
  const weightsGb = input.paramsBillions * bytes;
  const hiddenApprox = Math.sqrt(input.paramsBillions) * 1536;
  const layersApprox = Math.max(12, Math.round(Math.cbrt(input.paramsBillions) * 16));

  // Standard GQA/MHA KV cache vs DeepSeek-style MLA compressed latent cache (~22% of GQA footprint).
  const kvBytes = Math.max(1, bytes);
  const standardKvGb = (2 * layersApprox * hiddenApprox * 0.25 * input.batchSize * input.seqLen * kvBytes) / 1e9;
  const mlaKvGb = standardKvGb * 0.22;

  let gradientsGb = 0;
  let optimizerGb = 0;
  let activationsGb = 0;

  if (input.mode === 'training_adamw') {
    gradientsGb = input.paramsBillions * 2;
    // FP32 master weights (4B) + AdamW m (4B) + AdamW v (4B) = 12 bytes/param.
    optimizerGb = input.paramsBillions * 12;
    activationsGb = (input.batchSize * input.seqLen * hiddenApprox * layersApprox * 2 * 0.18) / 1e9;
  } else if (input.mode === 'lora_finetune') {
    const trainableRatio = 0.015;
    gradientsGb = input.paramsBillions * trainableRatio * 2;
    optimizerGb = input.paramsBillions * trainableRatio * 12;
    activationsGb = (input.batchSize * input.seqLen * hiddenApprox * layersApprox * 2 * 0.1) / 1e9;
  }

  const runtimeBufferGb = 1.2;
  const activeMem = input.mode === 'inference' ? standardKvGb : activationsGb;
  const activeMemMla = input.mode === 'inference' ? mlaKvGb : activationsGb * 0.88;
  const totalStandardGb = round2(weightsGb + gradientsGb + optimizerGb + activeMem + runtimeBufferGb);
  const totalWithMlaGb = round2(weightsGb + gradientsGb + optimizerGb + activeMemMla + runtimeBufferGb);

  let recommendedGpu = '1x RTX 4090 / L4 (24 GB)';
  if (totalStandardGb > 640) {
    recommendedGpu = '8x H200 (1,128 GB cluster, FSDP/ZeRO-3)';
  } else if (totalStandardGb > 160) {
    recommendedGpu = '8x H100 SXM (640 GB node, FSDP)';
  } else if (totalStandardGb > 80) {
    recommendedGpu = '2x H100 / A100 80 GB (or 1x H200 141 GB)';
  } else if (totalStandardGb > 48) {
    recommendedGpu = '1x H100 / A100 (80 GB)';
  } else if (totalStandardGb > 24) {
    recommendedGpu = '1x L40S / A6000 (48 GB)';
  }

  return {
    ...input,
    weightsGb: round2(weightsGb),
    gradientsGb: round2(gradientsGb),
    optimizerGb: round2(optimizerGb),
    activationsOrKvCacheGb: round2(activeMem),
    mlaLatentKvCacheGb: round2(mlaKvGb),
    totalStandardGb,
    totalWithMlaGb,
    recommendedGpu,
  };
}

export interface SavedTriageReport {
  reportId: string;
  title: string;
  ruleIds: string[];
  severity: Severity;
  createdIso: string;
  deduplicated: boolean;
}

const savedByIdempotencyKey = new Map<string, Omit<SavedTriageReport, 'deduplicated'>>();
let nextReportCounter = 1001;

export function saveTriageReport(
  params: { title: string; ruleIds: string[]; severity: Severity },
  idempotencyKey?: string,
): SavedTriageReport {
  const cleanKey = idempotencyKey?.trim();
  if (cleanKey && savedByIdempotencyKey.has(cleanKey)) {
    return { ...savedByIdempotencyKey.get(cleanKey)!, deduplicated: true };
  }
  const safeTitle = scrubSnippet(params.title).slice(0, 100) || 'Untitled ML Triage Report';
  const validRules = params.ruleIds
    .map((id) => id.trim().toUpperCase())
    .filter((id) => /^TD0(?:0[1-9]|1[0-2])$/.test(id))
    .slice(0, 12);

  const record: Omit<SavedTriageReport, 'deduplicated'> = {
    reportId: `TR-${nextReportCounter++}`,
    title: safeTitle,
    ruleIds: validRules,
    severity: params.severity,
    createdIso: new Date().toISOString().slice(0, 19) + 'Z',
  };
  if (cleanKey) {
    savedByIdempotencyKey.set(cleanKey, record);
    if (savedByIdempotencyKey.size > 500) {
      const firstKey = savedByIdempotencyKey.keys().next().value;
      if (firstKey) {
        savedByIdempotencyKey.delete(firstKey);
      }
    }
  }
  return { ...record, deduplicated: false };
}

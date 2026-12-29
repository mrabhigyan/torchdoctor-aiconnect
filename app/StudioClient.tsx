'use client';

// Client boundary for TorchDoctor Studio:
// 1. Wraps the workbench in AiConnectProvider with a public site key and /aiconnect/callback return route.
// 2. Exposes <AiSearch> and <AiChatPanel> connected to the stateless Streamable HTTP MCP server at /api/mcp,
//    with file attachments, ask-mode tool approval + approvalDetails, and custom renderToolResults cards.
// 3. Demonstrates existing-SDK interoperability via `new OpenAI(client.sdkOptions)` (`aiconnect.fetch`)
//    streaming a refactored PyTorch patch directly through the visitor's own AI Wallet or web account.

import { useMemo, useRef, useState } from 'react';
import OpenAI from 'openai';
import { AiConnect, answeringState } from '@tensorpass/aiconnect';
import {
  AiChatPanel,
  AiConnectProvider,
  AiSearch,
  ConnectButton,
  useAiConnect,
} from '@tensorpass/aiconnect-react';
import type { AiModuleHandle, ChatTurn, Locale } from '@tensorpass/aiconnect-react';
import '@tensorpass/aiconnect-react/styles.css';
import { chatPolicy } from '../lib/chatPolicy.mjs';
import {
  estimateVram,
  scanPythonCode,
} from '../lib/diagnostics.ts';
import type {
  CodeSample,
  DiagnosticRule,
  Precision,
  SavedTriageReport,
  ScanSummary,
  VramEstimateResult,
  WorkloadMode,
} from '../lib/diagnostics.ts';

const TOOL_LABELS: Record<string, string> = {
  list_rules: 'Listing TorchDoctor rules',
  scan_code: 'Scanning Python/PyTorch AST patterns',
  explain_rule: 'Reading rule root-cause & fix pattern',
  estimate_vram: 'Computing GPU VRAM & MLA cache roofline',
  save_report: 'Saving verified triage report',
};

const APPROVAL_POLICY = {
  mode: 'ask' as const,
  rules: [{ tool: 'save_report', effect: 'ask' as const }],
};

const DEFAULT_PUBLIC_SITE_KEY = 'tpk_GAJ1pQyeZiYl_EoZvx1TUJ-J';

function createClient(): AiConnect {
  return new AiConnect({
    siteKey: process.env.NEXT_PUBLIC_TENSORPASS_SITE_KEY || DEFAULT_PUBLIC_SITE_KEY,
    devId: process.env.NEXT_PUBLIC_TENSORPASS_DEV_ID || undefined,
    signInCallback: '/aiconnect/callback',
  });
}

function renderDiagnosticToolCards(turn: ChatTurn) {
  const cards = [];

  for (const [idx, entry] of turn.tools.entries()) {
    if (!entry.result) {
      continue;
    }
    try {
      if (entry.call.name === 'scan_code') {
        const parsed = JSON.parse(entry.result) as ScanSummary;
        cards.push(
          <div key={`scan-${idx}`} className="td-tool-card">
            <div className="td-tool-card-head">
              <span>Static Scan Summary ({parsed.scannedLines} lines)</span>
              <span>
                {parsed.criticalCount} critical · {parsed.highCount} high
              </span>
            </div>
            {parsed.findings.slice(0, 4).map((f) => (
              <div key={`${f.ruleId}-${f.line}`} style={{ marginTop: '0.3rem' }}>
                <strong>{f.ruleId}</strong> (line {f.line}, {f.severity}): {f.title}
              </div>
            ))}
          </div>,
        );
      } else if (entry.call.name === 'estimate_vram') {
        const vram = JSON.parse(entry.result) as VramEstimateResult;
        cards.push(
          <div key={`vram-${idx}`} className="td-tool-card">
            <div className="td-tool-card-head">
              <span>
                {vram.paramsBillions}B ({vram.precision.toUpperCase()} · {vram.mode})
              </span>
              <span>{vram.totalStandardGb} GB</span>
            </div>
            <div>
              Weights {vram.weightsGb} GB · Grads {vram.gradientsGb} GB · Opt {vram.optimizerGb} GB · MLA total{' '}
              <strong>{vram.totalWithMlaGb} GB</strong> ({vram.recommendedGpu})
            </div>
          </div>,
        );
      } else if (entry.call.name === 'save_report') {
        const saved = JSON.parse(entry.result) as SavedTriageReport;
        cards.push(
          <div key={`report-${idx}`} className="td-tool-card">
            <div className="td-tool-card-head">
              <span>Triage Report Recorded</span>
              <span>{saved.reportId}</span>
            </div>
            <div>
              {saved.title} · Rules: {saved.ruleIds.join(', ') || 'none'}
            </div>
          </div>,
        );
      }
    } catch {
      // Plain-text or error tool outputs render no structured card.
    }
  }

  return cards.length > 0 ? <div className="td-tool-cards">{cards}</div> : null;
}

function OpenAiSdkPatchBox({ code, summary }: { code: string; summary: ScanSummary }) {
  const { client, state, openPicker } = useAiConnect();
  const [patched, setPatched] = useState('');
  const [running, setRunning] = useState(false);
  const [sdkError, setSdkError] = useState('');
  const abortRef = useRef<AbortController | null>(null);

  const canAnswer = Boolean(answeringState(state));

  async function synthesizePatch() {
    if (!canAnswer) {
      openPicker();
      return;
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setPatched('');
    setSdkError('');
    setRunning(true);

    try {
      // Existing-SDK interoperability: official OpenAI JS SDK routed 100% through aiconnect.fetch in the browser.
      const openai = new OpenAI(client.sdkOptions);
      const findingsBrief = summary.findings
        .map((f) => `- ${f.ruleId} (line ${f.line}, ${f.severity}): ${f.title}`)
        .join('\n');

      const stream = await openai.chat.completions.create(
        {
          model: 'visitor-selected-model',
          stream: true,
          temperature: 0.2,
          messages: [
            {
              role: 'system',
              content:
                'You are TorchDoctor Auto-Patcher. Return a clean, runnable refactored Python module fixing every listed PyTorch/ML bug, followed by a 3-bullet verification note.',
            },
            {
              role: 'user',
              content: `Detected findings:\n${findingsBrief || 'Check for subtle PyTorch pitfalls.'}\n\nSource code:\n\`\`\`python\n${code.slice(0, 6000)}\n\`\`\``,
            },
          ],
        },
        { signal: controller.signal },
      );

      for await (const chunk of stream) {
        const delta = chunk.choices[0]?.delta?.content ?? '';
        if (delta) {
          setPatched((prev) => prev + delta);
        }
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        setSdkError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setRunning(false);
    }
  }

  return (
    <section className="panel-card">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Zero-Key Auto-Patch Synthesizer (OpenAI SDK via aiconnect.fetch)</h2>
          <p style={{ margin: '0.2rem 0 0', fontSize: '0.82rem', color: 'var(--muted)' }}>
            Runs <code>new OpenAI(client.sdkOptions)</code> directly in your browser through AI Wallet or your signed-in account.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '0.5rem' }}>
          {running ? (
            <button type="button" className="btn" onClick={() => abortRef.current?.abort()}>
              Stop Stream
            </button>
          ) : (
            <button type="button" className="btn btn-primary" onClick={() => void synthesizePatch()}>
              {canAnswer ? 'Synthesize Patched Module' : 'Connect AI to Synthesize Patch'}
            </button>
          )}
        </div>
      </div>
      {sdkError ? (
        <p role="alert" style={{ color: '#fda4af', fontSize: '0.84rem', margin: '0.4rem 0 0' }}>
          {sdkError}
        </p>
      ) : null}
      {patched ? <pre className="sdk-output">{patched}</pre> : null}
    </section>
  );
}

interface WorkbenchInnerProps {
  samples: readonly CodeSample[];
  rules: readonly DiagnosticRule[];
  locale: Locale;
  onLocaleChange: (next: Locale) => void;
}

function WorkbenchInner({ samples, rules, locale, onLocaleChange }: WorkbenchInnerProps) {
  const panelRef = useRef<AiModuleHandle>(null);
  const [activeSlug, setActiveSlug] = useState(samples[0].slug);
  const [code, setCode] = useState(samples[0].code);

  const [paramsBillions, setParamsBillions] = useState(7);
  const [precision, setPrecision] = useState<Precision>('bf16');
  const [mode, setMode] = useState<WorkloadMode>('training_adamw');
  const [batchSize, setBatchSize] = useState(4);
  const [seqLen, setSeqLen] = useState(4096);

  const scan = useMemo(() => scanPythonCode(code), [code]);
  const vram = useMemo(
    () => estimateVram({ paramsBillions, precision, mode, batchSize, seqLen }),
    [paramsBillions, precision, mode, batchSize, seqLen],
  );

  function selectSample(sample: CodeSample) {
    setActiveSlug(sample.slug);
    setCode(sample.code);
  }

  function askPanelForCurrentCode() {
    const matched = samples.find((s) => s.code === code);
    if (matched) {
      panelRef.current?.ask(
        `Scan the ${matched.slug} sample, explain the highest-risk bug, and show how to fix each finding.`,
      );
    } else {
      panelRef.current?.ask(
        `Scan this PyTorch code and explain every finding and fix:\n\n\`\`\`python\n${code.slice(0, 2600)}\n\`\`\``,
      );
    }
  }

  function askPanelToSaveReport() {
    const ids = scan.findings.map((f) => f.ruleId);
    const sev = scan.criticalCount > 0 ? 'critical' : 'high';
    panelRef.current?.ask(
      `Save a triage report titled "Audit of ${activeSlug}" with severity ${sev} and ruleIds ${JSON.stringify(ids)}.`,
    );
  }

  function askPanelForVram() {
    panelRef.current?.ask(
      `Estimate GPU VRAM for a ${paramsBillions}B model in ${precision} under ${mode} with batchSize ${batchSize} and seqLen ${seqLen}, and compare standard KV-cache vs MLA.`,
    );
  }

  return (
    <div className="studio-shell">
      <header className="hero-bar">
        <div>
          <div className="badge-row">
            <span className="pill">TensorPass AI Connect v0.1.30</span>
            <span className="pill pill-green">Stateless MCP · /api/mcp · SEP-2127 Discovery</span>
            <span className="pill">Zero Server API Keys</span>
          </div>
          <h1 className="hero-title">TorchDoctor AI Studio</h1>
          <p style={{ margin: '0.2rem 0 0', fontSize: '0.84rem', color: '#7dd3fc', fontWeight: 600 }}>
            Architected &amp; Built by Abhigyan Kumar Singh (@mrabhigyan)
          </p>
          <p className="hero-sub">
            Compiler-style PyTorch autograd, FP16 mixed-precision, holdout leakage, and Pickle-RCE diagnostic workbench.
            Every AI diagnosis, MCP tool loop, and auto-patch runs on <strong>your own AI account</strong> via AI Wallet,
            TensorPass, or OpenRouter.
          </p>
        </div>
        <div className="hero-controls">
          <label htmlFor="studio-locale" style={{ fontSize: '0.8rem', color: 'var(--muted)' }}>
            UI Locale
          </label>
          <select
            id="studio-locale"
            className="locale-select"
            value={locale}
            onChange={(e) => onLocaleChange(e.target.value as Locale)}
          >
            <option value="en">English (en)</option>
            <option value="fr">Français (fr)</option>
            <option value="he">עברית (he · RTL)</option>
            <option value="ar">العربية (ar · RTL)</option>
            <option value="zh">简体中文 (zh)</option>
          </select>
          <ConnectButton />
        </div>
      </header>

      <section className="search-strip" aria-label="Quick AI diagnostic search">
        <p className="search-strip-label">Instant MCP Answer Bar (AiSearch + /api/mcp)</p>
        <AiSearch
          mcp="/api/mcp"
          system={chatPolicy.instructions}
          guards={chatPolicy}
          placeholder="Ask about a TorchDoctor rule (TD001–TD012), FP16 overflow, Pickle RCE, or LLM VRAM…"
          suggestions={chatPolicy.sampleQuestions}
          toolLabels={TOOL_LABELS}
          renderToolResults={renderDiagnosticToolCards}
          credit
        />
      </section>

      <div className="grid-two">
        <div>
          <section className="panel-card">
            <div className="panel-header">
              <h2 className="panel-title">PyTorch &amp; LLM Training Code Editor</h2>
              <span style={{ fontSize: '0.82rem', color: scan.findingCount ? '#fda4af' : '#6ee7b7', fontWeight: 600 }}>
                {scan.findingCount === 0
                  ? '0 silent bugs detected'
                  : `${scan.findingCount} findings (${scan.criticalCount} critical, ${scan.highCount} high)`}
              </span>
            </div>

            <div className="sample-tabs">
              {samples.map((sample) => (
                <button
                  key={sample.slug}
                  type="button"
                  className={`btn ${activeSlug === sample.slug ? 'btn-active' : ''}`}
                  onClick={() => selectSample(sample)}
                >
                  {sample.title}
                </button>
              ))}
            </div>

            <textarea
              aria-label="Python or PyTorch source code"
              className="code-editor"
              value={code}
              onChange={(e) => setCode(e.target.value)}
              spellCheck={false}
            />

            <div className="action-bar">
              <button type="button" className="btn btn-primary" onClick={askPanelForCurrentCode}>
                Diagnose in AI Panel (MCP scan_code)
              </button>
              <button
                type="button"
                className="btn"
                disabled={scan.findingCount === 0}
                onClick={askPanelToSaveReport}
              >
                Save Triage Report (Tests Tool Approval Gate)
              </button>
            </div>
          </section>

          <OpenAiSdkPatchBox code={code} summary={scan} />
        </div>

        <div>
          <section className="panel-card">
            <div className="panel-header">
              <h2 className="panel-title">Live Static Findings ({scan.findingCount})</h2>
              <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>{rules.length} active rules</span>
            </div>

            {scan.findings.length === 0 ? (
              <p style={{ color: '#6ee7b7', margin: 0, fontSize: '0.9rem' }}>
                Clean pass — no silent PyTorch, FP16, leakage, or checkpoint RCE patterns matched.
              </p>
            ) : (
              <ul className="finding-list">
                {scan.findings.map((f) => (
                  <li key={`${f.ruleId}-${f.line}`} className="finding-item" data-severity={f.severity}>
                    <div className="finding-top">
                      <strong>
                        {f.ruleId} · Line {f.line}
                      </strong>
                      <span className="sev-tag" data-severity={f.severity}>
                        {f.severity} · {f.domain}
                      </span>
                    </div>
                    <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>{f.title}</div>
                    <div style={{ fontSize: '0.81rem', color: 'var(--muted)', marginTop: '0.2rem' }}>
                      {f.explanation}
                    </div>
                    {f.fixDiff ? <pre className="diff-box">{f.fixDiff}</pre> : null}
                    <div style={{ marginTop: '0.45rem' }}>
                      <button
                        type="button"
                        className="btn"
                        style={{ padding: '0.25rem 0.6rem', fontSize: '0.76rem' }}
                        onClick={() => panelRef.current?.ask(`Explain rule ${f.ruleId} in depth and show a safe PyTorch example.`)}
                      >
                        Ask AI to Explain {f.ruleId}
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="panel-card">
            <div className="panel-header">
              <h2 className="panel-title">LLM VRAM &amp; MLA Cache Roofline</h2>
              <button type="button" className="btn" onClick={askPanelForVram}>
                Analyze in AI Panel
              </button>
            </div>

            <div className="vram-controls">
              <label className="field-label">
                Parameters (Billions)
                <input
                  type="number"
                  min={0.5}
                  max={405}
                  step={0.5}
                  className="field-input"
                  value={paramsBillions}
                  onChange={(e) => setParamsBillions(Math.max(0.1, Math.min(1000, Number(e.target.value) || 1)))}
                />
              </label>

              <label className="field-label">
                Precision
                <select
                  className="field-input"
                  value={precision}
                  onChange={(e) => setPrecision(e.target.value as Precision)}
                >
                  <option value="bf16">BF16 (2 B/param)</option>
                  <option value="fp16">FP16 (2 B/param)</option>
                  <option value="fp8">FP8 (1 B/param)</option>
                  <option value="int4">INT4 (0.5 B/param)</option>
                </select>
              </label>

              <label className="field-label">
                Workload
                <select
                  className="field-input"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as WorkloadMode)}
                >
                  <option value="training_adamw">Full AdamW Training</option>
                  <option value="lora_finetune">LoRA Fine-Tuning (~1.5%)</option>
                  <option value="inference">Autoregressive Inference</option>
                </select>
              </label>

              <label className="field-label">
                Seq Length (Batch {batchSize})
                <select
                  className="field-input"
                  value={seqLen}
                  onChange={(e) => {
                    setSeqLen(Number(e.target.value));
                    if (Number(e.target.value) >= 32768) {
                      setBatchSize(1);
                    }
                  }}
                >
                  <option value={2048}>2,048 tokens</option>
                  <option value={4096}>4,096 tokens</option>
                  <option value={16384}>16,384 tokens</option>
                  <option value={65536}>65,536 tokens</option>
                </select>
              </label>
            </div>

            <div className="vram-summary">
              <div className="vram-metrics">
                <div className="metric-tile">
                  <div style={{ fontSize: '0.73rem', color: 'var(--muted)' }}>Standard Total</div>
                  <div className="metric-val">{vram.totalStandardGb} GB</div>
                </div>
                <div className="metric-tile">
                  <div style={{ fontSize: '0.73rem', color: 'var(--muted)' }}>With MLA Cache</div>
                  <div className="metric-val" style={{ color: '#6ee7b7' }}>
                    {vram.totalWithMlaGb} GB
                  </div>
                </div>
                <div className="metric-tile">
                  <div style={{ fontSize: '0.73rem', color: 'var(--muted)' }}>Weights / Opt</div>
                  <div className="metric-val" style={{ fontSize: '0.92rem' }}>
                    {vram.weightsGb} / {vram.optimizerGb} GB
                  </div>
                </div>
              </div>
              <div style={{ color: 'var(--muted)', fontSize: '0.8rem' }}>
                Recommended tier: <strong style={{ color: 'var(--text)' }}>{vram.recommendedGpu}</strong>
              </div>
            </div>
          </section>
        </div>
      </div>

      <AiChatPanel
        ref={panelRef}
        mcp="/api/mcp"
        system={chatPolicy.instructions}
        guards={chatPolicy}
        title="TorchDoctor AI Assistant"
        intro="Drop a .py file or pick a question — answers run on your own AI account and query TorchDoctor's MCP tools."
        placeholder="Ask to scan code, explain TD001–TD012, estimate VRAM, or save a triage report…"
        suggestions={chatPolicy.sampleQuestions}
        toolLabels={TOOL_LABELS}
        attachments={{}}
        approval={APPROVAL_POLICY}
        approvalDetails={(call) => {
          if (call.name !== 'save_report') {
            return undefined;
          }
          const args = (call.arguments ?? {}) as { title?: string; ruleIds?: string[]; severity?: string };
          return (
            <div className="td-approval-preview">
              <div>
                <strong>Report Title:</strong> {String(args.title ?? 'Untitled')}
              </div>
              <div>
                <strong>Severity:</strong> {String(args.severity ?? 'high')} · <strong>Rules:</strong>{' '}
                {Array.isArray(args.ruleIds) ? args.ruleIds.join(', ') : 'none'}
              </div>
            </div>
          );
        }}
        renderToolResults={renderDiagnosticToolCards}
        footer={<span>Built by Abhigyan Kumar Singh · Zero-key inference</span>}
        credit
      />
    </div>
  );
}

export function StudioClient({
  samples,
  rules,
}: {
  samples: readonly CodeSample[];
  rules: readonly DiagnosticRule[];
}) {
  const [client] = useState(createClient);
  const [locale, setLocale] = useState<Locale>('en');

  return (
    <AiConnectProvider client={client} locale={locale}>
      <WorkbenchInner samples={samples} rules={rules} locale={locale} onLocaleChange={setLocale} />
    </AiConnectProvider>
  );
}

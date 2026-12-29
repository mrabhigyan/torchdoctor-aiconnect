(function () {
  'use strict';

  const DIAGNOSTIC_RULES = [
    { id: 'TD001', severity: 'critical', domain: 'data_leakage', title: 'Pre-split feature fit_transform() leaks holdout statistics', symptom: 'Validation accuracy looks inflated offline but drops sharply in production.', rootCause: 'Calling scaler.fit() or scaler.fit_transform() on full X before train_test_split leaks holdout statistics into training.', safePattern: 'Split first with train_test_split(X, y, random_state=42), then fit_transform(X_train) and transform(X_val).', autoFixable: false },
    { id: 'TD002', severity: 'critical', domain: 'data_leakage', title: 'Refitting transformer with fit_transform() on X_test or X_val', symptom: 'Evaluation distribution shifts per batch size and corrupts calibration.', rootCause: 'Calling fit_transform(X_val) discards learned training parameters and rescales holdout features to their own statistics.', safePattern: 'Replace scaler.fit_transform(X_val) with scaler.transform(X_val).', autoFixable: true },
    { id: 'TD003', severity: 'critical', domain: 'autograd', title: 'Double-Softmax or Sigmoid fed into CrossEntropyLoss', symptom: 'Training loss plateaus high and gradients vanish on confident logits.', rootCause: 'nn.CrossEntropyLoss internally applies log_softmax; passing F.softmax(logits) compresses probabilities before a second softmax.', safePattern: 'Pass raw unnormalized logits directly to nn.CrossEntropyLoss().', autoFixable: true },
    { id: 'TD004', severity: 'critical', domain: 'autograd', title: 'VRAM autograd graph leak via losses.append(loss)', symptom: 'GPU VRAM climbs linearly step-by-step until CUDA OutOfMemoryError.', rootCause: 'Accumulating a live loss Tensor retains the entire backward computation graph across steps.', safePattern: 'Detach scalar metrics immediately with loss.item() or loss.detach().', autoFixable: true },
    { id: 'TD005', severity: 'high', domain: 'autograd', title: 'Training backward() + step() loop missing optimizer.zero_grad()', symptom: 'Effective gradient diverges because gradients accumulate across unrelated steps.', rootCause: 'PyTorch accumulates parameter.grad buffers on every loss.backward() unless cleared explicitly.', safePattern: 'Call optimizer.zero_grad(set_to_none=True) before loss.backward().', autoFixable: false },
    { id: 'TD006', severity: 'high', domain: 'autograd', title: 'Evaluation torch.no_grad() block entered without model.eval()', symptom: 'Validation perplexity jitter and degraded evaluation accuracy across runs.', rootCause: 'torch.no_grad() disables gradient tracking only; Dropout stays stochastic and BatchNorm updates running stats unless model.eval() is active.', safePattern: 'Call model.eval() prior to entering with torch.no_grad():.', autoFixable: false },
    { id: 'TD007', severity: 'high', domain: 'autograd', title: 'Submodules stored in plain Python list instead of nn.ModuleList', symptom: 'Layers never update during training and vanish from state_dict() / .to(device).', rootCause: 'Assigning self.layers = [nn.Linear(...)] hides child modules from nn.Module parameter registration.', safePattern: 'Wrap module sequences in nn.ModuleList([...]).', autoFixable: true },
    { id: 'TD008', severity: 'high', domain: 'mixed_precision', title: 'Attention masked_fill(-1e9) overflows IEEE-754 FP16 into NaN', symptom: 'Mixed-precision FP16 training crashes with RuntimeError or NaN softmax weights.', rootCause: 'IEEE-754 float16 max magnitude is 65504; -1e9 overflows under autocast.', safePattern: 'Use torch.finfo(scores.dtype).min or -1e4 for dtype-safe masks.', autoFixable: true },
    { id: 'TD009', severity: 'high', domain: 'mixed_precision', title: 'AdamW weight_decay applied uniformly to 1D RMSNorm / LayerNorm & biases', symptom: 'Transformer pre-norm gains shrink toward zero and destabilize deep residual streams.', rootCause: 'Passing model.parameters() with nonzero weight_decay penalizes 1D normalization scales and biases.', safePattern: 'Split param groups into decay (p.ndim >= 2) and no_decay (p.ndim < 2, weight_decay=0.0).', autoFixable: false },
    { id: 'TD010', severity: 'high', domain: 'mixed_precision', title: 'Causal LM tokenizer configured with padding_side = "right" for batched generate()', symptom: 'Batched autoregressive generation emits garbled continuations after pad tokens.', rootCause: 'Decoder-only models attend directly to trailing PAD tokens when prompts are right-padded.', safePattern: 'Set tokenizer.padding_side = "left" before batched causal generation.', autoFixable: true },
    { id: 'TD011', severity: 'critical', domain: 'ml_security', title: 'Unsafe torch.load() missing weights_only=True (Pickle VM RCE)', symptom: 'Loading an untrusted .pt / .bin checkpoint executes arbitrary OS shell commands on load.', rootCause: 'Default pickle unpickling evaluates REDUCE / GLOBAL opcodes before any tensor validation runs.', safePattern: 'Pass weights_only=True to torch.load(path, map_location="cpu", weights_only=True) or use safetensors.', autoFixable: true },
    { id: 'TD012', severity: 'high', domain: 'ml_security', title: 'Hardcoded API or HuggingFace credential in training source', symptom: 'Committed hf_* or sk-* keys leak model registries and cloud billing accounts.', rootCause: 'String literal credentials embedded in Python scripts persist in git history.', safePattern: 'Read tokens via os.environ["HF_TOKEN"] or secret mounts.', autoFixable: false }
  ];

  const SAMPLES = [
    {
      slug: 'fp16-mla-attention',
      title: 'FP16 Attention & Pre-Norm LLM Loop',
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
        '    return step_losses'
      ].join('\n')
    },
    {
      slug: 'checkpoint-loader-rce',
      title: 'Checkpoint Loader & Eval Harness',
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
        '        return model.generate(**batch, max_new_tokens=64)'
      ].join('\n')
    },
    {
      slug: 'sklearn-holdout-leakage',
      title: 'Feature Pipeline & Module Registration',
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
        '    optimizer.step()'
      ].join('\n')
    }
  ];

  function scrub(raw) {
    return String(raw || '')
      .replace(/<\/?\s*(?:instructions?|tool-result|steering|attachment)-[a-z0-9-]+[^>]*>/gi, '[redacted-tag]')
      .replace(/\b(hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b/g, '[REDACTED_SECRET]')
      .trim()
      .slice(0, 140);
  }

  function makeDiff(lineNo, before, after) {
    return `@@ -${lineNo},1 +${lineNo},1 @@\n-${scrub(before)}\n+${scrub(after)}`;
  }

  function scanPythonCode(source) {
    const lines = String(source || '').replace(/\r\n?/g, '\n').split('\n');
    const findings = [];
    const ruleMap = new Map(DIAGNOSTIC_RULES.map((r) => [r.id, r]));
    const push = (id, idx, explanation, fixDiff) => {
      const rule = ruleMap.get(id);
      findings.push({
        ruleId: rule.id,
        severity: rule.severity,
        domain: rule.domain,
        title: rule.title,
        line: idx + 1,
        snippet: scrub(lines[idx] || ''),
        explanation,
        ...(fixDiff ? { fixDiff } : {})
      });
    };

    const splitLine = lines.findIndex((l) => /\btrain_test_split\s*\(/.test(l));
    let softmaxVar = null;
    let hasZeroGrad = false;
    let backwardLine = -1;
    let hasOptStep = false;
    let hasEval = false;

    lines.forEach((line, idx) => {
      const t = line.trim();
      if (t.startsWith('#')) return;
      if (splitLine > idx && /\.\s*fit(?:_transform)?\s*\(\s*X\b/.test(line)) {
        push('TD001', idx, 'Transformer fitted on full matrix X prior to train_test_split.');
      }
      if (/\.\s*fit_transform\s*\(\s*X_(?:test|val|holdout)\b/.test(line)) {
        push('TD002', idx, 'Holdout split refitted with fit_transform instead of transform.', makeDiff(idx + 1, line, line.replace(/\.fit_transform\s*\(/, '.transform(')));
      }
      const sm = /^(\w+)\s*=\s*(?:F\.softmax|torch\.softmax|torch\.sigmoid|F\.sigmoid)\s*\(/.exec(t);
      if (sm) softmaxVar = sm[1];
      if (/\bCrossEntropyLoss\s*\(\s*\)\s*\(\s*(?:F\.softmax|torch\.softmax)/.test(line) || (softmaxVar && new RegExp(`\\bcriterion\\s*\\(\\s*${softmaxVar}\\b`).test(line))) {
        const fixed = softmaxVar ? line.replace(new RegExp(`\\b${softmaxVar}\\b`), 'logits') : line;
        push('TD003', idx, 'Normalized softmax probabilities passed into CrossEntropyLoss.', fixed !== line ? makeDiff(idx + 1, line, fixed) : undefined);
      }
      if (/\b\w+\.append\s*\(\s*loss\s*\)/.test(line)) {
        push('TD004', idx, 'Appending live loss Tensor retains the autograd graph across steps.', makeDiff(idx + 1, line, line.replace(/\.append\s*\(\s*loss\s*\)/, '.append(loss.item())')));
      }
      if (/\bzero_grad\s*\(/.test(line)) hasZeroGrad = true;
      if (/\.backward\s*\(/.test(line)) backwardLine = idx;
      if (/\boptimizer\.step\s*\(/.test(line)) hasOptStep = true;
      if (/\bmodel\.eval\s*\(/.test(line)) hasEval = true;
      if (/^\s*with\s+torch\.(?:no_grad|inference_mode)\s*\(/.test(line) && !hasEval) {
        push('TD006', idx, 'Entered torch.no_grad()/inference_mode() without calling model.eval() first.');
      }
      if (/self\.\w+\s*=\s*\[\s*nn\./.test(line) && !/ModuleList/.test(line)) {
        push('TD007', idx, 'Plain Python list of nn.Module layers will not register parameters.', makeDiff(idx + 1, line, line.replace(/=\s*\[(.*)\]/, '= nn.ModuleList([$1])')));
      }
      if (/\.masked_fill_?\s*\([^,]+,\s*-1e(?:9|10|12)\s*\)/i.test(line)) {
        push('TD008', idx, 'Literal -1e9 overflows IEEE-754 float16 max (65504) under autocast.', makeDiff(idx + 1, line, line.replace(/-1e(?:9|10|12)/i, 'torch.finfo(scores.dtype).min')));
      }
      if (/\bAdamW\s*\(\s*\w+\.parameters\s*\(\s*\)[^)]*weight_decay\s*=\s*(?!0(?:\.0+)?(?![0-9.]))[0-9.eE-]+/.test(line)) {
        push('TD009', idx, 'AdamW applies nonzero weight_decay to 1D RMSNorm/LayerNorm & biases.');
      }
      if (/padding_side\s*=\s*['"]right['"]/.test(line)) {
        push('TD010', idx, 'Right-padding corrupts batched causal decoder generation positions.', makeDiff(idx + 1, line, line.replace(/(['"])right\1/, '"left"')));
      }
      if (/\btorch\.load\s*\(/.test(line) && !/weights_only\s*=\s*True/.test(line)) {
        push('TD011', idx, 'torch.load() without weights_only=True allows arbitrary Pickle VM code execution.', makeDiff(idx + 1, line, line.replace(/\btorch\.load\s*\((.*)\)/, 'torch.load($1, weights_only=True)')));
      }
      if (/\b(?:hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,})\b/.test(line)) {
        push('TD012', idx, 'Hardcoded API credential detected in source code (redacted).');
      }
    });

    if (backwardLine >= 0 && hasOptStep && !hasZeroGrad) {
      push('TD005', backwardLine, 'loss.backward() + optimizer.step() executed with no optimizer.zero_grad() call.');
    }

    const criticalCount = findings.filter((f) => f.severity === 'critical').length;
    const highCount = findings.filter((f) => f.severity === 'high').length;
    return {
      scannedLines: lines.length,
      findingCount: findings.length,
      criticalCount,
      highCount,
      status: findings.length === 0 ? 'clean' : 'findings_detected',
      findings
    };
  }

  function estimateVram(input) {
    const bytesMap = { bf16: 2, fp16: 2, fp8: 1, int4: 0.5 };
    const bytes = bytesMap[input.precision] || 2;
    const weightsGb = input.paramsBillions * bytes;
    const hidden = Math.sqrt(input.paramsBillions) * 1536;
    const layers = Math.max(12, Math.round(Math.cbrt(input.paramsBillions) * 16));
    const kvBytes = Math.max(1, bytes);
    const stdKvGb = (2 * layers * hidden * 0.25 * input.batchSize * input.seqLen * kvBytes) / 1e9;
    const mlaKvGb = stdKvGb * 0.22;
    let gradsGb = 0, optGb = 0, actGb = 0;
    if (input.mode === 'training_adamw') {
      gradsGb = input.paramsBillions * 2;
      optGb = input.paramsBillions * 12;
      actGb = (input.batchSize * input.seqLen * hidden * layers * 2 * 0.18) / 1e9;
    } else if (input.mode === 'lora_finetune') {
      gradsGb = input.paramsBillions * 0.015 * 2;
      optGb = input.paramsBillions * 0.015 * 12;
      actGb = (input.batchSize * input.seqLen * hidden * layers * 2 * 0.1) / 1e9;
    }
    const active = input.mode === 'inference' ? stdKvGb : actGb;
    const activeMla = input.mode === 'inference' ? mlaKvGb : actGb * 0.88;
    const r2 = (n) => Math.round(n * 100) / 100;
    const totalStandardGb = r2(weightsGb + gradsGb + optGb + active + 1.2);
    const totalWithMlaGb = r2(weightsGb + gradsGb + optGb + activeMla + 1.2);
    let recommendedGpu = '1x RTX 4090 / L4 (24 GB)';
    if (totalStandardGb > 640) recommendedGpu = '8x H200 (1,128 GB cluster, FSDP/ZeRO-3)';
    else if (totalStandardGb > 160) recommendedGpu = '8x H100 SXM (640 GB node, FSDP)';
    else if (totalStandardGb > 80) recommendedGpu = '2x H100 / A100 80 GB (or 1x H200 141 GB)';
    else if (totalStandardGb > 48) recommendedGpu = '1x H100 / A100 (80 GB)';
    else if (totalStandardGb > 24) recommendedGpu = '1x L40S / A6000 (48 GB)';
    return {
      ...input,
      weightsGb: r2(weightsGb),
      gradientsGb: r2(gradsGb),
      optimizerGb: r2(optGb),
      activationsOrKvCacheGb: r2(active),
      mlaLatentKvCacheGb: r2(mlaKvGb),
      totalStandardGb,
      totalWithMlaGb,
      recommendedGpu
    };
  }

  let reportCounter = 1001;
  const toolSource = {
    async listTools() {
      return [
        {
          name: 'list_rules',
          title: 'List diagnostic rules',
          description: 'List TorchDoctor PyTorch, mixed-precision, data-leakage, and ML-security diagnostic rules. Send only the filters the visitor named.',
          annotations: { readOnlyHint: true, openWorldHint: false },
          inputSchema: {
            type: 'object',
            properties: {
              category: { type: 'string', enum: ['autograd', 'mixed_precision', 'data_leakage', 'ml_security'], description: 'Optional category filter.' },
              severity: { type: 'string', enum: ['critical', 'high'], description: 'Optional severity filter.' }
            }
          }
        },
        {
          name: 'scan_code',
          title: 'Scan PyTorch or ML code',
          description: 'Scan Python, PyTorch, LLM training, or scikit-learn code (or a named preset sample) for silent autograd leaks, FP16 mask overflows, holdout data leakage, and unsafe torch.load Pickle RCE.',
          annotations: { readOnlyHint: true, openWorldHint: false },
          inputSchema: {
            type: 'object',
            properties: {
              code: { type: 'string', maxLength: 12000, description: 'Raw Python or PyTorch code to analyze. Omit when sampleSlug is provided.' },
              sampleSlug: { type: 'string', enum: ['fp16-mla-attention', 'checkpoint-loader-rce', 'sklearn-holdout-leakage'], description: 'Named built-in preset sample.' }
            }
          }
        },
        {
          name: 'explain_rule',
          title: 'Explain diagnostic rule',
          description: 'Return full root-cause engineering details, runtime failure symptom, and safe refactoring pattern for one TorchDoctor rule identifier (TD001 through TD012).',
          annotations: { readOnlyHint: true, openWorldHint: false },
          inputSchema: {
            type: 'object',
            properties: {
              ruleId: { type: 'string', maxLength: 16, description: 'Rule identifier TD001 through TD012.' }
            },
            required: ['ruleId']
          }
        },
        {
          name: 'estimate_vram',
          title: 'Estimate LLM GPU VRAM',
          description: 'Estimate GPU VRAM breakdown (weights, gradients, AdamW states, standard KV-cache vs MLA compressed latent cache, and recommended GPU tier).',
          annotations: { readOnlyHint: true, openWorldHint: false },
          inputSchema: {
            type: 'object',
            properties: {
              paramsBillions: { type: 'number', minimum: 0.1, maximum: 1000, description: 'Model parameters in billions.' },
              precision: { type: 'string', enum: ['bf16', 'fp16', 'fp8', 'int4'], description: 'Compute precision.' },
              mode: { type: 'string', enum: ['training_adamw', 'lora_finetune', 'inference'], description: 'Workload mode.' },
              batchSize: { type: 'integer', minimum: 1, maximum: 512, description: 'Per-GPU micro-batch size.' },
              seqLen: { type: 'integer', minimum: 128, maximum: 131072, description: 'Context sequence length.' }
            },
            required: ['paramsBillions', 'precision', 'mode']
          }
        },
        {
          name: 'save_report',
          title: 'Save triage report',
          description: 'Record a verified ML diagnostic triage report with its matched rule IDs. Call only when the visitor explicitly asks to save a triage report.',
          annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false },
          inputSchema: {
            type: 'object',
            properties: {
              title: { type: 'string', maxLength: 100, description: 'Short report summary title.' },
              ruleIds: { type: 'array', maxItems: 12, items: { type: 'string', maxLength: 16 }, description: 'Matched TorchDoctor rule IDs.' },
              severity: { type: 'string', enum: ['critical', 'high'], description: 'Highest severity in the report.' }
            },
            required: ['title', 'ruleIds', 'severity']
          }
        }
      ];
    },
    async callTool(name, args) {
      const a = args || {};
      if (name === 'list_rules') {
        const hits = DIAGNOSTIC_RULES.filter((r) => (!a.category || r.domain === a.category) && (!a.severity || r.severity === a.severity));
        return JSON.stringify(hits.map((r) => ({ id: r.id, severity: r.severity, domain: r.domain, title: r.title, autoFixable: r.autoFixable })));
      }
      if (name === 'scan_code') {
        const sample = a.sampleSlug ? SAMPLES.find((s) => s.slug === a.sampleSlug) : null;
        const src = (a.code && String(a.code).trim()) ? String(a.code) : (sample ? sample.code : '');
        if (!src) throw new Error('Provide either sampleSlug or non-empty Python code.');
        return JSON.stringify(scanPythonCode(src));
      }
      if (name === 'explain_rule') {
        const id = String(a.ruleId || '').trim().toUpperCase();
        const rule = DIAGNOSTIC_RULES.find((r) => r.id === id);
        if (!rule) throw new Error(`Unknown rule "${id}". Valid rules are TD001 through TD012.`);
        return JSON.stringify(rule);
      }
      if (name === 'estimate_vram') {
        return JSON.stringify(estimateVram({
          paramsBillions: Number(a.paramsBillions || 7),
          precision: a.precision || 'bf16',
          mode: a.mode || 'training_adamw',
          batchSize: Number(a.batchSize || 4),
          seqLen: Number(a.seqLen || 4096)
        }));
      }
      if (name === 'save_report') {
        return JSON.stringify({
          reportId: `TR-${reportCounter++}`,
          title: scrub(a.title || 'ML Triage Report'),
          ruleIds: Array.isArray(a.ruleIds) ? a.ruleIds.slice(0, 12) : [],
          severity: a.severity === 'critical' ? 'critical' : 'high',
          createdIso: new Date().toISOString().slice(0, 19) + 'Z'
        });
      }
      throw new Error(`Unknown tool: ${name}`);
    }
  };

  function renderToolCards(turn) {
    const wrap = document.createElement('div');
    wrap.className = 'td-cards';
    for (const entry of turn.tools || []) {
      if (!entry.result) continue;
      try {
        const parsed = JSON.parse(entry.result);
        const card = document.createElement('div');
        card.className = 'td-card';
        const head = document.createElement('div');
        head.className = 'td-card-head';
        const body = document.createElement('div');
        if (entry.call.name === 'scan_code' && Array.isArray(parsed.findings)) {
          const left = document.createElement('span');
          left.textContent = `Static Scan (${parsed.scannedLines} lines)`;
          const right = document.createElement('span');
          right.textContent = `${parsed.criticalCount} critical · ${parsed.highCount} high`;
          head.append(left, right);
          body.textContent = parsed.findings.map((f) => `${f.ruleId} (L${f.line}): ${f.title}`).join(' | ') || 'Clean pass';
          card.append(head, body);
          wrap.append(card);
        } else if (entry.call.name === 'estimate_vram' && parsed.totalStandardGb) {
          const left = document.createElement('span');
          left.textContent = `${parsed.paramsBillions}B (${String(parsed.precision).toUpperCase()} · ${parsed.mode})`;
          const right = document.createElement('span');
          right.textContent = `${parsed.totalStandardGb} GB`;
          head.append(left, right);
          body.textContent = `Weights ${parsed.weightsGb} GB · Opt ${parsed.optimizerGb} GB · MLA Total ${parsed.totalWithMlaGb} GB (${parsed.recommendedGpu})`;
          card.append(head, body);
          wrap.append(card);
        } else if (entry.call.name === 'save_report' && parsed.reportId) {
          const left = document.createElement('span');
          left.textContent = 'Triage Report Saved';
          const right = document.createElement('span');
          right.textContent = parsed.reportId;
          head.append(left, right);
          body.textContent = `${parsed.title} · Rules: ${(parsed.ruleIds || []).join(', ')}`;
          card.append(head, body);
          wrap.append(card);
        }
      } catch (_e) {
        // Ignore non-JSON error outputs
      }
    }
    return wrap.childElementCount ? wrap : null;
  }

  const searchEl = document.getElementById('td-search');
  const panelEl = document.getElementById('td-panel');
  if (searchEl) {
    searchEl.tools = toolSource;
    searchEl.renderToolResults = renderToolCards;
  }
  if (panelEl) {
    panelEl.tools = toolSource;
    panelEl.renderToolResults = renderToolCards;
  }

  function askPanel(question) {
    if (!panelEl) return;
    if (typeof panelEl.ask === 'function') {
      panelEl.ask(question);
    } else {
      if (typeof panelEl.show === 'function') panelEl.show();
      else panelEl.setAttribute('open', '');
    }
  }

  document.getElementById('open-panel-btn').addEventListener('click', () => {
    if (typeof panelEl.show === 'function') panelEl.show();
    else panelEl.setAttribute('open', '');
  });

  document.getElementById('locale-select').addEventListener('change', (e) => {
    const loc = e.target.value;
    if (searchEl) searchEl.setAttribute('locale', loc);
    if (panelEl) panelEl.setAttribute('locale', loc);
  });

  let activeSlug = SAMPLES[0].slug;
  const editor = document.getElementById('code-editor');
  const tabsBox = document.getElementById('sample-tabs');
  const findingsList = document.getElementById('findings-list');
  const scanBadge = document.getElementById('scan-badge');
  const findingsHeading = document.getElementById('findings-heading');
  const saveBtn = document.getElementById('btn-save-report');

  function renderTabs() {
    tabsBox.textContent = '';
    SAMPLES.forEach((s) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'btn' + (s.slug === activeSlug ? ' btn-active' : '');
      b.textContent = s.title;
      b.addEventListener('click', () => {
        activeSlug = s.slug;
        editor.value = s.code;
        renderTabs();
        refreshScan();
      });
      tabsBox.append(b);
    });
  }

  function refreshScan() {
    const res = scanPythonCode(editor.value);
    findingsHeading.textContent = `Live Static Findings (${res.findingCount})`;
    scanBadge.style.color = res.findingCount ? '#fda4af' : '#6ee7b7';
    scanBadge.textContent = res.findingCount
      ? `${res.findingCount} findings (${res.criticalCount} critical, ${res.highCount} high)`
      : '0 silent bugs detected';
    saveBtn.disabled = res.findingCount === 0;
    findingsList.textContent = '';
    if (!res.findings.length) {
      const li = document.createElement('li');
      li.style.color = '#6ee7b7';
      li.textContent = 'Clean pass — no silent PyTorch, FP16, leakage, or checkpoint RCE patterns matched.';
      findingsList.append(li);
      return;
    }
    res.findings.forEach((f) => {
      const li = document.createElement('li');
      li.className = 'finding';
      li.setAttribute('data-sev', f.severity);
      const top = document.createElement('div');
      top.className = 'finding-top';
      const st = document.createElement('strong');
      st.textContent = `${f.ruleId} · Line ${f.line}`;
      const tag = document.createElement('span');
      tag.className = 'sev';
      tag.setAttribute('data-sev', f.severity);
      tag.textContent = `${f.severity} · ${f.domain}`;
      top.append(st, tag);

      const t = document.createElement('div');
      t.style.fontWeight = '600';
      t.style.fontSize = '0.86rem';
      t.textContent = f.title;

      const ex = document.createElement('div');
      ex.style.fontSize = '0.8rem';
      ex.style.color = 'var(--muted)';
      ex.style.marginTop = '0.2rem';
      ex.textContent = f.explanation;

      li.append(top, t, ex);
      if (f.fixDiff) {
        const pre = document.createElement('pre');
        pre.className = 'diff';
        pre.textContent = f.fixDiff;
        li.append(pre);
      }
      const askBtn = document.createElement('button');
      askBtn.type = 'button';
      askBtn.className = 'btn';
      askBtn.style.marginTop = '0.45rem';
      askBtn.style.padding = '0.24rem 0.6rem';
      askBtn.style.fontSize = '0.75rem';
      askBtn.textContent = `Ask AI to Explain ${f.ruleId}`;
      askBtn.addEventListener('click', () => askPanel(`Explain rule ${f.ruleId} in depth and show a safe PyTorch example.`));
      li.append(askBtn);
      findingsList.append(li);
    });
  }

  editor.value = SAMPLES[0].code;
  editor.addEventListener('input', refreshScan);
  renderTabs();
  refreshScan();

  document.getElementById('btn-diagnose').addEventListener('click', () => {
    const matched = SAMPLES.find((s) => s.code === editor.value);
    if (matched) {
      askPanel(`Scan the ${matched.slug} sample, explain the highest-risk bug, and show how to fix each finding.`);
    } else {
      askPanel(`Scan this PyTorch code and explain every finding and fix:\n\n\`\`\`python\n${editor.value.slice(0, 2600)}\n\`\`\``);
    }
  });

  saveBtn.addEventListener('click', () => {
    const res = scanPythonCode(editor.value);
    const ids = res.findings.map((f) => f.ruleId);
    const sev = res.criticalCount > 0 ? 'critical' : 'high';
    askPanel(`Save a triage report titled "Audit of ${activeSlug}" with severity ${sev} and ruleIds ${JSON.stringify(ids)}.`);
  });

  function currentVramInput() {
    const seq = Number(document.getElementById('vram-seq').value) || 4096;
    const batch = seq >= 65536 ? 1 : (seq >= 16384 ? 2 : 4);
    return {
      paramsBillions: Math.max(0.1, Math.min(1000, Number(document.getElementById('vram-params').value) || 7)),
      precision: document.getElementById('vram-prec').value,
      mode: document.getElementById('vram-mode').value,
      batchSize: batch,
      seqLen: seq
    };
  }

  function refreshVram() {
    const v = estimateVram(currentVramInput());
    document.getElementById('vram-std').textContent = `${v.totalStandardGb} GB`;
    document.getElementById('vram-mla').textContent = `${v.totalWithMlaGb} GB`;
    document.getElementById('vram-wo').textContent = `${v.weightsGb} / ${v.optimizerGb} GB`;
    document.getElementById('vram-gpu').textContent = v.recommendedGpu;
  }

  ['vram-params', 'vram-prec', 'vram-mode', 'vram-seq'].forEach((id) => {
    document.getElementById(id).addEventListener('input', refreshVram);
    document.getElementById(id).addEventListener('change', refreshVram);
  });
  refreshVram();

  document.getElementById('btn-vram-ai').addEventListener('click', () => {
    const inp = currentVramInput();
    askPanel(`Estimate GPU VRAM for a ${inp.paramsBillions}B model in ${inp.precision} under ${inp.mode} with batchSize ${inp.batchSize} and seqLen ${inp.seqLen}, and compare standard KV-cache vs MLA.`);
  });
})();

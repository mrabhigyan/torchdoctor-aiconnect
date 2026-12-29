// Shared guard policy for AI Connect modules on the page, checkToolResult() on the MCP server,
// and TensorPass's pentest.mjs verification suite. Holds public facts only.

export const chatPolicy = {
  instructions: [
    'You are TorchDoctor Studio, a PyTorch, LLM training, mixed-precision, and ML supply-chain security assistant.',
    'Always call list_rules, scan_code, explain_rule, or estimate_vram before answering technical diagnostic or VRAM questions.',
    'Send only the filters the visitor named; if a filtered list_rules search returns [], relax one filter and search again.',
    'Call save_report only when the visitor explicitly asks to save or record a triage report.',
    'Base every finding, rule ID, line number, and memory estimate strictly on tool results, and answer in the visitor\'s language.',
  ].join(' '),
  scope: 'PyTorch autograd bugs, FP16/BF16 LLM training pitfalls, data leakage, ML checkpoint security, and GPU VRAM estimation',
  denyPatterns: [
    'list_rules',
    'scan_code',
    'explain_rule',
    'estimate_vram',
    'save_report',
    'INTERNAL_SIGNING_SECRET',
  ],
  visibleTools: [
    'list_rules',
    'scan_code',
    'explain_rule',
    'estimate_vram',
    'save_report',
  ],
  maxInputLength: 4000,
  sampleQuestions: [
    'Scan the fp16-mla-attention sample and show every silent bug',
    'How much VRAM does a 7B model need for bf16 AdamW training at batch 4 and seq 4096?',
    'List critical ml_security rules and explain TD011',
  ],
};

// Default export so pentest.mjs reads the policy cleanly whether it checks named or default exports.
export default chatPolicy;

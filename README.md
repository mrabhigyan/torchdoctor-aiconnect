# TorchDoctor AI Studio — Powered by TensorPass AI Connect (by Abhigyan Kumar Singh)

[![Author: Abhigyan Kumar Singh](https://img.shields.io/badge/Author-Abhigyan_Kumar_Singh-0f172a.svg?style=flat-square)](https://mrabhigyan.github.io)
[![CI](https://github.com/mrabhigyan/torchdoctor-aiconnect/actions/workflows/ci.yml/badge.svg)](https://github.com/mrabhigyan/torchdoctor-aiconnect/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live_Studio-mrabhigyan.github.io%2Ftorchdoctor--aiconnect-0284c7.svg?style=flat-square)](https://mrabhigyan.github.io/torchdoctor-aiconnect/)
[![TensorPass AI Connect](https://img.shields.io/badge/TensorPass-AI_Connect_v0.1.30-0ea5e9.svg?style=flat-square)](https://github.com/tensorpass/aiconnect)
[![MCP Streamable HTTP](https://img.shields.io/badge/MCP-Stateless_Streamable_HTTP_%2B_SEP--2127-10b981.svg?style=flat-square)](https://modelcontextprotocol.io)

> **Created, Architected & Maintained by [Abhigyan Kumar Singh](https://mrabhigyan.github.io)** ([@mrabhigyan](https://github.com/mrabhigyan)) — AI / ML Systems, GPU Kernel & Security Engineer (`singhabhigyankumar@gmail.com`)
>
> **Try it Live in Your Browser (Zero Install):** **[https://mrabhigyan.github.io/torchdoctor-aiconnect/](https://mrabhigyan.github.io/torchdoctor-aiconnect/)** *(connect with AI Wallet or OpenRouter in 1 click)*

**Zero-Key PyTorch, Mixed-Precision LLM, Holdout Leakage & Pickle-RCE Diagnostic Workbench running on each visitor's own AI account.**

Built with **[`@tensorpass/aiconnect`](https://github.com/tensorpass/aiconnect)** (`v0.1.30`), **[`@tensorpass/aiconnect-react`](https://www.npmjs.com/package/@tensorpass/aiconnect-react)**, Next.js 16 App Router, React 19, and a stateless Streamable HTTP **Model Context Protocol (MCP)** server.

---

## Why TorchDoctor Studio + TensorPass AI Connect?

Most catastrophic PyTorch and LLM training bugs never throw an exception—FP16 `-1e9` causal mask overflows silently produce `NaN` weights, `losses.append(loss)` retains autograd graphs until `CUDA OutOfMemoryError`, pre-split `.fit_transform(X)` leaks holdout statistics, and `torch.load()` without `weights_only=True` allows arbitrary Pickle VM code execution.

Hosting a public AI code-auditing workbench traditionally requires holding expensive LLM API keys on the server and rate-limiting every developer behind a shared billing quota. **With TensorPass AI Connect:**
- **Zero server inference cost & zero provider keys on the server** — Every diagnosis, MCP tool call loop, and synthesized patch runs on the visitor's own ChatGPT, Claude, Gemini, Grok, OpenRouter, or TensorPass plan via **AI Wallet** or browser PKCE web sign-in.
- **Origin-local deterministic MCP tools (`/api/mcp`)** — Static analysis, unified-diff generation, and VRAM / DeepSeek-MLA cache roofline calculations stay fast, deterministic, and rate-limited on the app's own origin.

---

## TensorPass AI Connect Features Demonstrated

| Capability | Implementation in TorchDoctor Studio |
| --- | --- |
| **React Interface Modules** | `<AiSearch>` instant answer bar + `<AiChatPanel>` docked assistant with programmatic `ref.ask(...)` triggers from every editor & finding card |
| **Existing AI SDK (`aiconnect.fetch`)** | `OpenAiSdkPatchBox` runs the official `openai` JS SDK (`new OpenAI(client.sdkOptions)`) directly in the browser to stream refactored Python fixes |
| **Stateless Streamable HTTP MCP** | `app/api/mcp/route.ts` creates a fresh `McpServer` + `WebStandardStreamableHTTPServerTransport` (`sessionIdGenerator: undefined`, `maxRequestBodySize: 16_384`, `405` on `GET`/`DELETE`) |
| **Tool Approval + Idempotency** | `save_report` is gated by `approval={{ mode: 'ask', rules: [{ tool: 'save_report', effect: 'ask' }] }}` with custom `approvalDetails`, and deduplicated on the server via `IDEMPOTENCY_KEY_META` (`app.tensorpass/idempotencyKey`) |
| **Attachments & Custom Result Cards** | `attachments={{}}` allows dropping `.py` / `.txt` / `.pdf` files into the chat; `renderToolResults` renders severity summaries, VRAM cards, and report receipts |
| **SEP-2127 MCP Discovery** | Serves `/mcp/server-card` (`application/mcp-server-card+json`), `<link rel="mcp" href="/mcp/server-card">`, and `/.well-known/ai-catalog.json` (`application/ai-catalog+json`), verified with `discoverMcpServer()` |
| **5-Language + RTL Support** | Live UI locale switcher across `en`, `fr`, `he` (RTL), `ar` (RTL), and `zh`, styled with `--aic-*` CSS design tokens |
| **Hardening & CSP** | Shared `lib/chatPolicy.mjs` enforced in browser guards and server `checkToolResult()`, `60 req/min` IPv4 + IPv6 `/64` rate limiter, OAuth PKCE `/aiconnect/callback` route (`finishSignIn()`), and `Content-Security-Policy` built from `LOCAL_CONNECT_SOURCES` |

---

## Architecture

```mermaid
sequenceDiagram
    participant Dev as Visitor Browser (Studio UI)
    participant Wallet as AI Wallet / Web Account
    participant LLM as Visitor's Chosen LLM
    participant MCP as Stateless /api/mcp

    Dev->>Wallet: Connect AI (or use 3 free answers with site key)
    Dev->>MCP: listTools() (list_rules, scan_code, explain_rule, estimate_vram, save_report)
    Dev->>Wallet: Stream chat / OpenAI SDK request (aiconnect.fetch)
    Wallet->>LLM: Request signed with visitor's own account
    LLM-->>Wallet: Tool call (e.g. scan_code / estimate_vram / save_report)
    Wallet-->>Dev: Streamed tool call
    Note over Dev: Ask-mode approval card shown for save_report
    Dev->>MCP: POST /api/mcp (with IDEMPOTENCY_KEY_META & 16 KB cap)
    MCP-->>Dev: Guard-checked JSON result (checkToolResult)
    Dev->>Wallet: Continue conversation with tool result
    Wallet-->>Dev: Final diagnosis + custom renderToolResults cards
```

---

## Quickstart

Requires **Node.js 22.18+** (tested on **Node.js 26.13.0**):

```bash
npm install
npm test
npm run build
npm start
```

Open **http://localhost:3000** in a browser with [AI Wallet](https://tensorpass.app/wallet) installed (or sign in with OpenRouter / TensorPass directly in the connect window).

### Adding Your Public TensorPass Site Key

Create a site key for your domain to unlock **3 free answers per 24h** for visitors without AI Wallet, **Sign in with TensorPass**, **Explore** listing, and the Claude/ChatGPT MCP connector:

```bash
npx @tensorpass/aiconnect site-key your-domain.example
```

1. Add `NEXT_PUBLIC_TENSORPASS_SITE_KEY=tpk_...` to `.env.local` (and your hosting provider's environment variables).
2. Put `tensorpass-key=tpk_...` in `public/.well-known/tensorpass-site.txt` (or a `_tensorpass.<domain>` DNS TXT record).

---

## Verification & Security Hardening

Run the unit & protocol test suite (`diagnostics.test.ts` + `route.test.ts`):

```bash
npm test
npm run typecheck
```

Verify against TensorPass's official `aiconnect-mcp-tools` and `aiconnect-hardening` suites (while `npm start` is running on port 3000):

```bash
# 1. Tool schema, naming, annotations, bounds & call verification
node ../aiconnect/integrations/claude-code/skills/aiconnect-mcp-tools/scripts/mcp-check.mjs \
  --url http://localhost:3000/api/mcp --calls calls.json

# 2. Guard policy & salted envelope pen-test (offline, CI-ready)
node ../aiconnect/integrations/claude-code/skills/aiconnect-hardening/scripts/pentest.mjs \
  --unit --policy lib/chatPolicy.mjs

# 3. Live HTTP MCP server hostile-payload & 429 burst rate-limit pen-test
node ../aiconnect/integrations/claude-code/skills/aiconnect-hardening/scripts/pentest.mjs \
  --mcp http://localhost:3000/api/mcp --policy lib/chatPolicy.mjs
```

---

## Author

Built by **[Abhigyan Kumar Singh](https://mrabhigyan.github.io)** ([@mrabhigyan](https://github.com/mrabhigyan)). Licensed under Apache-2.0.

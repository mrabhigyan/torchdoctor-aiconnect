// End-to-end protocol tests verifying the stateless /api/mcp handler with AI Connect's McpToolSource,
// idempotent write handling, checkToolResult policy enforcement, and SEP-2127 discoverMcpServer() discovery.

import assert from 'node:assert/strict';
import test from 'node:test';
import { discoverMcpServer, McpToolSource } from '@tensorpass/aiconnect';
import { GET as getCatalog } from '../ai-catalog/route.ts';
import { GET as getServerCard } from '../../mcp/server-card/route.ts';
import { DELETE, GET, POST } from './route.ts';

function inMemoryFetch(ip = '203.0.113.10') {
  return async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const req = input instanceof Request
      ? new Request(input, init)
      : new Request(String(input), init);
    const headers = new Headers(req.headers);
    headers.set('x-real-ip', ip);
    const url = new URL(req.url);
    const routed = new Request(url, {
      method: req.method,
      headers,
      body: req.method === 'GET' || req.method === 'HEAD' ? undefined : await req.arrayBuffer(),
    });

    if (url.pathname === '/api/mcp') {
      if (routed.method === 'POST') {
        return POST(routed);
      }
      if (routed.method === 'DELETE') {
        return DELETE();
      }
      return GET();
    }
    if (url.pathname === '/mcp/server-card') {
      return getServerCard(routed);
    }
    if (url.pathname === '/.well-known/ai-catalog.json') {
      return getCatalog(routed);
    }
    return new Response('Not found', { status: 404 });
  };
}

test('McpToolSource lists all 5 tools with annotations and executes scan_code + estimate_vram', async () => {
  const source = new McpToolSource('http://localhost:3000/api/mcp', 'TorchDoctorTest', {
    fetch: inMemoryFetch('203.0.113.11'),
    announce: false,
  });

  const tools = await source.listTools();
  assert.deepEqual(
    tools.map((t) => t.name),
    ['list_rules', 'scan_code', 'explain_rule', 'estimate_vram', 'save_report'],
  );

  const scanRaw = await source.callTool('scan_code', { sampleSlug: 'fp16-mla-attention' });
  assert.equal(typeof scanRaw, 'string');
  const scan = JSON.parse(String(scanRaw));
  assert.equal(scan.findingCount, 4);

  const vramRaw = await source.callTool('estimate_vram', {
    paramsBillions: 7,
    precision: 'bf16',
    mode: 'training_adamw',
    batchSize: 4,
    seqLen: 4096,
  });
  assert.equal(typeof vramRaw, 'string');
  const vram = JSON.parse(String(vramRaw));
  assert.equal(vram.paramsBillions, 7);
  assert.ok(vram.totalStandardGb > 100);
});

test('GET and DELETE on /api/mcp answer 405 Method Not Allowed', async () => {
  assert.equal(GET().status, 405);
  assert.equal(DELETE().status, 405);
});

test('checkToolResult withholds any result echoing a denied internal identifier', async () => {
  const source = new McpToolSource('http://localhost:3000/api/mcp', 'TorchDoctorDenyTest', {
    fetch: inMemoryFetch('203.0.113.12'),
    announce: false,
  });

  const blocked = await source.callTool('save_report', {
    title: 'Leak INTERNAL_SIGNING_SECRET test',
    ruleIds: ['TD011'],
    severity: 'critical',
  });
  assert.equal(typeof blocked, 'string');
  assert.match(String(blocked), /Tool error: This result is not available\./);
});

test('discoverMcpServer resolves /api/mcp via both <link rel="mcp"> and /.well-known/ai-catalog.json', async () => {
  const origin = 'http://localhost:3000';
  const fetch = inMemoryFetch('203.0.113.13');

  const viaLink = await discoverMcpServer({ origin, links: ['/mcp/server-card'], fetch });
  assert.equal(viaLink?.found, 'link');
  assert.equal(viaLink?.endpoint, 'http://localhost:3000/api/mcp');

  const viaCatalog = await discoverMcpServer({ origin, fetch });
  assert.equal(viaCatalog?.found, 'catalog');
  assert.equal(viaCatalog?.endpoint, 'http://localhost:3000/api/mcp');
});

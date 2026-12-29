// Serves the MCP Server Card (application/mcp-server-card+json) linked via <link rel="mcp" href="/mcp/server-card">
// and referenced by /.well-known/ai-catalog.json so discoverMcpServer() and the TensorPass app find /api/mcp automatically.

export function GET(request: Request): Response {
  const parsed = new URL(request.url);
  const proto = request.headers.get('x-forwarded-proto')?.split(',')[0]?.trim()
    || parsed.protocol.replace(/:$/, '');
  const host = request.headers.get('x-forwarded-host')?.split(',')[0]?.trim()
    || request.headers.get('host')?.trim()
    || parsed.host;
  const origin = `${proto}://${host}`;

  const card = {
    $schema: 'https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json',
    name: `${host}/torchdoctor`,
    title: 'TorchDoctor Studio MCP',
    version: '0.1.0',
    description: 'Scan PyTorch & LLM code for silent autograd, FP16, data-leakage, and Pickle-RCE bugs, and estimate GPU VRAM.',
    remotes: [
      {
        type: 'streamable-http',
        url: `${origin}/api/mcp`,
      },
    ],
  };

  return new Response(JSON.stringify(card, null, 2), {
    status: 200,
    headers: {
      'Content-Type': 'application/mcp-server-card+json; charset=utf-8',
      'Cache-Control': 'public, max-age=300',
    },
  });
}

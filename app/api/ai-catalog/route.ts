// Serves SEP-2127 AI Catalog (/.well-known/ai-catalog.json via Next.js rewrite) pointing to /mcp/server-card
// for zero-configuration MCP server discovery by discoverMcpServer() and TensorPass connectors.

export function GET(request: Request): Response {
  const host = new URL(request.url).hostname;
  const catalog = {
    specVersion: '1.0',
    entries: [
      {
        identifier: `urn:air:${host}:mcp:torchdoctor`,
        type: 'application/mcp-server-card+json',
        url: '/mcp/server-card',
      },
    ],
  };

  return new Response(JSON.stringify(catalog, null, 2), {
    status: 200,
    headers: {
      'Content-Type': 'application/ai-catalog+json; charset=utf-8',
      'Cache-Control': 'public, max-age=300',
    },
  });
}

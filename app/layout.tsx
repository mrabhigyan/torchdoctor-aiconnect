// Root server layout advertising /mcp/server-card via <link rel="mcp"> for zero-setup MCP discovery.

import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import './globals.css';

export const metadata: Metadata = {
  title: 'TorchDoctor Studio by Abhigyan Kumar Singh · TensorPass AI Connect',
  description:
    'Engineered by Abhigyan Kumar Singh — Interactive PyTorch autograd, FP16 mixed-precision, data-leakage, Pickle-RCE & GPU VRAM diagnostic studio powered by TensorPass AI Connect, stateless MCP tools, and aiconnect.fetch.',
  authors: [{ name: 'Abhigyan Kumar Singh', url: 'https://mrabhigyan.github.io' }],
  creator: 'Abhigyan Kumar Singh',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="mcp" href="/mcp/server-card" />
      </head>
      <body>{children}</body>
    </html>
  );
}

// Next.js configuration with SEP-2127 /.well-known/ai-catalog.json rewrite and a strict
// Content-Security-Policy whose connect-src includes OpenRouter, TensorPass, and LOCAL_CONNECT_SOURCES.

import type { NextConfig } from 'next';
import { LOCAL_CONNECT_SOURCES } from '@tensorpass/aiconnect/local-connection';

const connectSources = [
  "'self'",
  'https://openrouter.ai',
  'https://plan.tensorpass.app',
  ...LOCAL_CONNECT_SOURCES,
];

const cspHeader = [
  "default-src 'self'",
  "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' data: blob:",
  "font-src 'self' data:",
  "worker-src 'self' blob:",
  `connect-src ${connectSources.join(' ')}`,
  "frame-ancestors 'none'",
].join('; ');

const nextConfig: NextConfig = {
  turbopack: { root: import.meta.dirname },
  outputFileTracingRoot: import.meta.dirname,
  async rewrites() {
    return [
      {
        source: '/.well-known/ai-catalog.json',
        destination: '/api/ai-catalog',
      },
    ];
  },
  async headers() {
    return [
      {
        source: '/(.*)',
        headers: [
          { key: 'Content-Security-Policy', value: cspHeader },
          { key: 'X-Content-Type-Options', value: 'nosniff' },
          { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
        ],
      },
    ];
  },
};

export default nextConfig;

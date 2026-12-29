// Dedicated lightweight OAuth PKCE return page for TensorPass and OpenRouter web sign-ins.

import type { Metadata } from 'next';
import { CallbackClient } from './CallbackClient.tsx';

export const metadata: Metadata = {
  title: 'Completing Sign-In · TorchDoctor Studio',
  robots: { index: false, follow: false },
};

export default function SignInCallbackPage() {
  return <CallbackClient />;
}

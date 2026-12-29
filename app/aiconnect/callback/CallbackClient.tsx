'use client';

// Completes the OAuth 2 PKCE popup handshake and hands the credential back to the opener tab.

import { useEffect } from 'react';
import { finishSignIn } from '@tensorpass/aiconnect/callback';

export function CallbackClient() {
  useEffect(() => {
    finishSignIn();
  }, []);

  return (
    <main style={{ padding: '2rem', fontFamily: 'system-ui, sans-serif', color: '#e2e8f0', background: '#090d16', minHeight: '100vh' }}>
      <p>Sign-in complete. You can close this window if it does not close automatically.</p>
    </main>
  );
}

// Server entry rendering the TorchDoctor Studio workbench with initial preset catalog data.

import { CODE_SAMPLES, DIAGNOSTIC_RULES } from '../lib/diagnostics.ts';
import { StudioClient } from './StudioClient.tsx';

export default function HomePage() {
  return <StudioClient samples={CODE_SAMPLES} rules={DIAGNOSTIC_RULES} />;
}

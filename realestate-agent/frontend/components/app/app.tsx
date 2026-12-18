'use client';

import type { AppConfig } from '@/app-config';
import { ViewController } from '@/components/app/view-controller';
import { VoiceSessionProvider } from '@/components/voice/voice-session-provider';
import { useAgentErrors } from '@/hooks/useAgentErrors';

/** Session-wide side effects; render once inside a VoiceSessionProvider. */
export function AppSetup() {
  useAgentErrors();

  return null;
}

interface AppProps {
  appConfig: AppConfig;
}

/** Full-screen session UI of the standalone chat page (app/(widget)/chat). The page's layout
 * provides the <Toaster>. */
export function App({ appConfig }: AppProps) {
  return (
    <VoiceSessionProvider>
      <AppSetup />
      <main className="grid h-svh grid-cols-1 place-content-center">
        <ViewController appConfig={appConfig} />
      </main>
    </VoiceSessionProvider>
  );
}

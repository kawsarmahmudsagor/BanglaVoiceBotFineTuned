export interface AppConfig {
  pageTitle: string;
  pageDescription: string;
  companyName: string;

  supportsChatInput: boolean;

  logo: string;
  startButtonText: string;
  accent?: string;
  logoDark?: string;
  accentDark?: string;

  // Set when the config came from the remote config endpoint (NEXT_PUBLIC_APP_CONFIG_ENDPOINT).
  sandboxId?: string;
}

export const APP_CONFIG_DEFAULTS: AppConfig = {
  companyName: 'Horizon Realty',
  pageTitle: 'Horizon Realty Voice Assistant',
  pageDescription: 'Talk to our real estate assistant to find and book your next home',

  supportsChatInput: true,

  logo: '/logo.svg',
  accent: '#1e3a5f',
  logoDark: '/logo-dark.svg',
  accentDark: '#d9a544',
  startButtonText: 'Start call',

  sandboxId: undefined,
};

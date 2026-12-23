// The API key is typed in by the user and kept in sessionStorage: it survives a
// reload but not the tab. Never read it from a VITE_* variable, because Vite
// inlines those in the bundle, where any visitor could read the key.
const STORAGE_KEY = 'newaisci.apiKey';

export const UNAUTHORIZED_EVENT = 'newaisci:unauthorized';

export const getApiKey = (): string => sessionStorage.getItem(STORAGE_KEY) ?? '';

export const setApiKey = (key: string): void => {
  const trimmed = key.trim();
  if (trimmed) {
    sessionStorage.setItem(STORAGE_KEY, trimmed);
  } else {
    sessionStorage.removeItem(STORAGE_KEY);
  }
};

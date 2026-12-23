import axios from 'axios';
import { getApiKey, UNAUTHORIZED_EVENT } from './apiKey';

// Same-origin by default: Vite proxies /api to the FastAPI server (see
// vite.config.js), and a deployment is expected to do the same.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

api.interceptors.request.use((config) => {
  const key = getApiKey();
  if (key) {
    config.headers.set('X-API-Key', key);
  }
  return config;
});

api.interceptors.response.use(undefined, (error) => {
  if (error.response?.status === 401) {
    window.dispatchEvent(new CustomEvent(UNAUTHORIZED_EVENT, { detail: error }));
  }
  return Promise.reject(error);
});

export const workflowApi = {
  getState: () => api.get('/session/state'),
  
  getHypotheses: () => api.get('/session/hypotheses'),
  
  initializeGoal: (data: any) => api.post('/goal/initialize', data),
  
  runScoping: () => api.post('/workflow/scoping'),
  
  runLiterature: (maxResults = 5, sources = ['arxiv']) => 
    api.post('/workflow/literature', { max_results: maxResults, sources }),
  
  runHypotheses: (count = 5) => api.post('/workflow/hypotheses', { count }),
  
  generateProtocol: (hypothesisId: string) => api.post(`/workflow/protocol/${hypothesisId}`),
  
  runAnalysis: (hypothesisId: string, filePath: string | null = null) => 
    api.post(`/workflow/analysis/${hypothesisId}`, { file_path: filePath }),
  
  runWriting: () => api.post('/workflow/writing'),
  
  uploadCsv: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post('/upload/csv', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },
};

/**
 * Turn a failed request into a sentence a scientist can act on.
 *
 * Pages used to end every catch in `console.error`, so a failure looked
 * exactly like work still in progress: a spinner that never stopped.
 */
export function describeError(error: any): string {
  const status = error?.response?.status;
  const detail = error?.response?.data?.detail;

  if (status === 401) {
    return "Le serveur refuse la requête (401) : la clé d'API est absente ou invalide.";
  }
  if (status === 404) {
    return `Introuvable (404) : ${detail || "la ressource demandée n'existe pas."}`;
  }
  if (status === 422) {
    return 'Requête invalide (422) : le serveur a refusé les paramètres envoyés.';
  }
  if (status === 502 || status === 503 || status === 504) {
    // What the dev-server proxy answers when the backend is not running.
    return `Le serveur d'API ne répond pas (${status}). Démarrez-le avec : python -m uvicorn api.server:app --port 8000`;
  }
  if (status >= 500) {
    return `Erreur interne du serveur (${status}) : ${detail || 'consultez les journaux du backend.'}`;
  }
  if (error?.code === 'ECONNABORTED') {
    return "Délai dépassé : le serveur n'a pas répondu à temps. L'opération se poursuit peut-être côté serveur.";
  }
  if (error?.message === 'Network Error') {
    return "Serveur injoignable. Démarrez-le avec : python -m uvicorn api.server:app --port 8000";
  }
  return detail || error?.message || 'Erreur inconnue.';
}

export default api;

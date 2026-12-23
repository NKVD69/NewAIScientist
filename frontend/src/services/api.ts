import type { Hypothesis, Paper, Results, Scoping, SessionState } from '../types';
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

export interface GoalInput { title: string; description: string; domain: string }

export const workflowApi = {
  getState: () => api.get<SessionState>('/session/state'),
  getHypotheses: () => api.get<Hypothesis[]>('/session/hypotheses'),
  getPapers: () => api.get<Paper[]>('/session/papers'),
  getScoping: () => api.get<Scoping>('/session/scoping'),
  getResults: () => api.get<Results>('/session/results'),

  initializeGoal: (goal: GoalInput) => api.post('/goal/initialize', goal),
  runScoping: () => api.post('/workflow/scoping'),
  runLiterature: (maxResults: number, sources: string[]) =>
    api.post('/workflow/literature', { max_results: maxResults, sources }),
  runHypotheses: (count: number) => api.post('/workflow/hypotheses', { count }),
  runReview: () => api.post('/workflow/review'),
  // null lets the server size the tournament from the number of hypotheses.
  runTournament: () => api.post('/workflow/tournament', { num_matches: null }),
  runEvolution: () => api.post('/workflow/evolution'),
  generateProtocol: (hypothesisId: string) => api.post(`/workflow/protocol/${hypothesisId}`),
  runAnalysis: (hypothesisId: string, filePath: string) =>
    api.post(`/workflow/analysis/${hypothesisId}`, { file_path: filePath }),
  runWriting: () => api.post('/workflow/writing'),

  uploadCsv: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post<{ path: string }>('/upload/csv', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },

  downloadManuscript: (format: 'docx' | 'tex') =>
    api.get<Blob>(`/session/manuscript/${format}`, { responseType: 'blob' }),
};

export default api;

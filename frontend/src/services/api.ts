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

export default api;

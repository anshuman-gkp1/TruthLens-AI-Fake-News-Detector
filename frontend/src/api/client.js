// frontend/src/api/client.js
// Axios API client — all backend calls go through here

import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

const client = axios.create({
  baseURL: API_BASE,
  timeout: 30000,   // 30s — fact checking can be slow
  headers: { 'Content-Type': 'application/json' },
});

// ── Response interceptor — normalize errors ──────────────────────────────────
client.interceptors.response.use(
  (response) => response.data,
  (error) => {
    const message =
      error.response?.data?.detail ||
      error.response?.data?.message ||
      error.message ||
      'Network error. Is the API server running?';
    return Promise.reject(new Error(message));
  }
);

export const api = {
  predict:        (text, url, runFactCheck) =>
    client.post('/predict', { text, url, run_fact_check: runFactCheck }),

  explain:        (text, method = 'both') =>
    client.post('/explain', { text, method }),

  analyzeUrl:     (url) =>
    client.post('/analyze-url', { url }),

  checkHealth:    () =>
    client.get('/health'),

  getSource:      (domain) =>
    client.get(`/source/${domain}`),
};

export default api;

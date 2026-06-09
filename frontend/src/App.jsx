// frontend/src/App.jsx
// Main application component

import { useState, useCallback } from 'react';
import './index.css';
import { api } from './api/client';
import ResultCard from './components/ResultCard';

const LOADING_STEPS = [
  { id: 'ml',   label: '🧠 Running ML models (BERT + baseline)...' },
  { id: 'fact', label: '🔍 Verifying claims via Wikipedia & Fact Check...' },
  { id: 'src',  label: '📊 Scoring source credibility...' },
  { id: 'ens',  label: '⚖️  Computing ensemble trust score...' },
];

const DEMO_TEXTS = [
  {
    label: 'Real Article',
    text: 'Apple Inc. reported record quarterly revenue of $119.6 billion for Q1 2022, up 11% year-over-year. CEO Tim Cook said strong iPhone 13 demand and growing services division drove results. Apple employs over 164,000 people worldwide and is headquartered in Cupertino, California.',
    url: 'https://apnews.com/article/apple-earnings',
  },
  {
    label: 'Fake News',
    text: 'BREAKING: Scientists at MIT have confirmed that 5G towers emit radiation that causes cancer! The government and WHO are hiding this TRUTH. Major pharma companies have bribed officials to suppress a natural cure. Share this before they DELETE IT!!!',
    url: 'https://beforeitsnews.com/health/secret-5g',
  },
];

function LoadingCard({ step }) {
  return (
    <div className="loading-card">
      <div className="spinner" />
      <p style={{ color: 'var(--text-secondary)', marginBottom: 8 }}>
        Analyzing article...
      </p>
      <div className="loading-steps">
        {LOADING_STEPS.map((s, i) => (
          <div
            key={s.id}
            className={`step ${i === step ? 'active' : i < step ? 'done' : ''}`}
          >
            {i < step ? '✅' : i === step ? '⏳' : '○'} {s.label}
          </div>
        ))}
      </div>
    </div>
  );
}

export default function App() {
  const [text, setText]               = useState('');
  const [url, setUrl]                 = useState('');
  const [runFactCheck, setRunFactCheck] = useState(true);
  const [loading, setLoading]         = useState(false);
  const [loadStep, setLoadStep]       = useState(0);
  const [result, setResult]           = useState(null);
  const [error, setError]             = useState('');

  const simulate = useCallback((onDone) => {
    setLoadStep(0);
    let step = 0;
    const iv = setInterval(() => {
      step++;
      setLoadStep(step);
      if (step >= LOADING_STEPS.length - 1) {
        clearInterval(iv);
        onDone();
      }
    }, runFactCheck ? 1800 : 700);
  }, [runFactCheck]);

  const handleAnalyze = useCallback(async () => {
    if (!text.trim()) return;
    setLoading(true);
    setResult(null);
    setError('');

    simulate(async () => {
      try {
        const data = await api.predict(text, url || null, runFactCheck);
        setResult(data);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
        setLoadStep(0);
      }
    });
  }, [text, url, runFactCheck, simulate]);

  const handleDemo = useCallback((demo) => {
    setText(demo.text);
    setUrl(demo.url);
  }, []);

  const handleClear = useCallback(() => {
    setText('');
    setUrl('');
    setResult(null);
    setError('');
  }, []);

  return (
    <>
      {/* ── Navbar ── */}
      <nav className="navbar">
        <div className="container navbar-inner">
          <a href="/" className="logo">
            <div className="logo-icon">🔎</div>
            TruthLens
            <span className="logo-tag">AI</span>
          </a>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <a
              href="http://localhost:8000/docs"
              target="_blank"
              rel="noopener noreferrer"
              className="btn-secondary"
              style={{ fontSize: '0.8rem', padding: '8px 16px' }}
            >
              API Docs ↗
            </a>
          </div>
        </div>
      </nav>

      <div className="container">
        {/* ── Hero ── */}
        <div className="hero">
          <div className="hero-glow" />
          <div className="hero-badge">⚡ Powered by BERT + spaCy + Fact Check API</div>
          <h1>
            Detect <span className="highlight">Fake News</span><br />
            with AI Precision
          </h1>
          <p>
            Paste any article or URL. Our system analyzes writing style,
            verifies specific claims, and checks source credibility — in seconds.
          </p>

          {/* Demo buttons */}
          <div style={{ display: 'flex', gap: 8, justifyContent: 'center', flexWrap: 'wrap' }}>
            {DEMO_TEXTS.map((d) => (
              <button
                key={d.label}
                className="btn-secondary"
                onClick={() => handleDemo(d)}
              >
                Try: {d.label}
              </button>
            ))}
          </div>
        </div>

        {/* ── Input Card ── */}
        <div className="input-card">
          <label className="input-label" htmlFor="article-text">
            Article Text or Headline
          </label>
          <textarea
            id="article-text"
            className="text-area"
            placeholder="Paste news article text here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            disabled={loading}
          />

          <input
            id="source-url"
            className="url-input"
            type="url"
            placeholder="Source URL (optional) — e.g. https://reuters.com/article/..."
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            disabled={loading}
          />

          <div className="input-actions">
            <button
              id="analyze-btn"
              className="btn-primary"
              onClick={handleAnalyze}
              disabled={loading || !text.trim()}
            >
              {loading ? '⏳ Analyzing...' : '🔎 Analyze'}
            </button>

            <label className="toggle-group">
              <input
                type="checkbox"
                checked={runFactCheck}
                onChange={(e) => setRunFactCheck(e.target.checked)}
                disabled={loading}
              />
              Run Fact Check (slower, ~5s)
            </label>

            {(text || result) && (
              <button className="btn-secondary" onClick={handleClear} disabled={loading}>
                Clear
              </button>
            )}
          </div>
        </div>

        {/* ── Error ── */}
        {error && (
          <div className="error-card">
            ❌ {error}
            <div style={{ fontSize: '0.75rem', marginTop: 6, color: 'var(--text-muted)' }}>
              Make sure the API server is running: <code>uvicorn backend.main:app --reload</code>
            </div>
          </div>
        )}

        {/* ── Loading ── */}
        {loading && <LoadingCard step={loadStep} />}

        {/* ── Result ── */}
        {result && !loading && <ResultCard result={result} />}
      </div>

      {/* ── Footer ── */}
      <footer style={{
        textAlign: 'center',
        padding: '40px 0 24px',
        color: 'var(--text-muted)',
        fontSize: '0.8rem',
        borderTop: '1px solid var(--border)',
        marginTop: 40,
      }}>
        TruthLens — AI Fake News Detection Platform · Built with BERT, FastAPI, spaCy, React
        <br />
        <span style={{ fontSize: '0.7rem' }}>
          Resume Project · Not a substitute for professional journalism
        </span>
      </footer>
    </>
  );
}

// frontend/src/components/ResultCard.jsx
// Renders the complete analysis result with all signal breakdowns

import { useState } from 'react';

const VERDICT_META = {
  REAL:         { icon: '✅', color: 'real',        textColor: '#10b981', label: 'Real News' },
  LIKELY_REAL:  { icon: '🟡', color: 'likely-real', textColor: '#34d399', label: 'Likely Real' },
  UNCERTAIN:    { icon: '⚪', color: 'uncertain',   textColor: '#f59e0b', label: 'Uncertain' },
  LIKELY_FAKE:  { icon: '🟠', color: 'likely-fake', textColor: '#f97316', label: 'Likely Fake' },
  FAKE:         { icon: '🔴', color: 'fake',        textColor: '#ef4444', label: 'Fake News' },
};

const CLAIM_BADGE = {
  SUPPORTED:   'badge-supported',
  PARTIAL:     'badge-partial',
  NOT_FOUND:   'badge-not_found',
  CONTRADICTED:'badge-contradicted',
};

function ConfidenceRing({ confidence, color }) {
  const r = 30;
  const circumference = 2 * Math.PI * r;
  const filled = circumference * Math.min(confidence, 1);
  const empty  = circumference - filled;
  // Start arc at 12 o'clock (top) — offset by 1/4 circumference
  const dashOffset = circumference * 0.25;

  return (
    <div className="confidence-ring">
      <svg width="80" height="80" viewBox="0 0 80 80">
        <circle className="track" cx="40" cy="40" r={r} strokeWidth="6" />
        <circle
          className="fill"
          cx="40" cy="40" r={r}
          strokeWidth="6"
          stroke={color}
          strokeDasharray={`${filled} ${empty}`}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dasharray 0.6s ease' }}
        />
      </svg>
      <div className="confidence-label">
        <span className="value" style={{ color }}>{Math.round(confidence * 100)}%</span>
        <span className="unit">conf.</span>
      </div>
    </div>
  );
}

function ScoreBar({ value, color }) {
  return (
    <div className="bar">
      <div
        className="bar-fill"
        style={{ width: `${value * 100}%`, background: color }}
      />
    </div>
  );
}

function ScoreItem({ label, value, color }) {
  const display = value !== null && value !== undefined ? (value * 100).toFixed(1) : 'N/A';
  return (
    <div className="score-item">
      <div className="label">{label}</div>
      <div className="value" style={{ color }}>{display !== 'N/A' ? `${display}` : '—'}</div>
      {value != null && <ScoreBar value={value} color={color} />}
    </div>
  );
}

function getScoreColor(val) {
  if (val == null) return '#6b7280';
  if (val >= 0.7)  return '#10b981';
  if (val >= 0.5)  return '#f59e0b';
  return '#ef4444';
}

export default function ResultCard({ result }) {
  const [activeTab, setActiveTab] = useState('overview');

  const meta = VERDICT_META[result.final_verdict] || VERDICT_META.UNCERTAIN;
  const scores = result.scores || {};
  const factCheck = result.fact_check || {};
  const claimResults = result.claim_results || [];
  const evidenceUrls = result.evidence_urls || [];

  return (
    <div className="result-card">
      {/* ── Verdict Banner ── */}
      <div className={`verdict-banner ${meta.color}`}>
        <div className="verdict-left">
          <span className="verdict-icon">{meta.icon}</span>
          <div className="verdict-text">
            <h2 style={{ color: meta.textColor }}>{meta.label}</h2>
            <p>Score: {(result.final_score * 100).toFixed(1)}% credibility</p>
          </div>
        </div>
        <ConfidenceRing confidence={result.final_confidence} color={meta.textColor} />
      </div>

      {/* ── Source pill ── */}
      {result.source?.domain && (
        <div style={{ padding: '12px 24px', borderBottom: '1px solid var(--border)' }}>
          <div className="source-pill">
            <div
              className="source-dot"
              style={{ background: getScoreColor(result.source.score) }}
            />
            {result.source.domain} — {result.source.verdict}
            {result.source.score != null && ` (${(result.source.score * 100).toFixed(0)}%)`}
          </div>
        </div>
      )}

      {/* ── Tabs ── */}
      <div style={{ padding: '20px 24px 0' }}>
        <div className="tab-group">
          {['overview', 'fact-check', 'explanation'].map(tab => (
            <button
              key={tab}
              className={`tab ${activeTab === tab ? 'active' : ''}`}
              onClick={() => setActiveTab(tab)}
            >
              {tab === 'overview'    && '📊 Scores'}
              {tab === 'fact-check'  && `🔍 Claims (${claimResults.length})`}
              {tab === 'explanation' && '💡 Why?'}
            </button>
          ))}
        </div>
      </div>

      {/* ── Tab: Scores Overview ── */}
      {activeTab === 'overview' && (
        <>
          <div className="scores-grid">
            <ScoreItem label="ML Model"      value={scores.ml_score}         color={getScoreColor(scores.ml_score)} />
            <ScoreItem label="BERT"           value={scores.bert_score}       color={getScoreColor(scores.bert_score)} />
            <ScoreItem label="Baseline"       value={scores.baseline_score}   color={getScoreColor(scores.baseline_score)} />
            <ScoreItem label="Fact Check"     value={scores.fact_check_score} color={getScoreColor(scores.fact_check_score)} />
            <ScoreItem label="Source"         value={scores.source_score}     color={getScoreColor(scores.source_score)} />
            <ScoreItem label="Final Score"    value={result.final_score}      color={meta.textColor} />
          </div>

          {/* Stats bar */}
          <div className="stats-bar">
            <div className="stat">
              <div className="num">{factCheck.claims_checked || 0}</div>
              <div className="desc">Claims checked</div>
            </div>
            <div className="stat">
              <div className="num" style={{ color: '#10b981' }}>{factCheck.claims_supported || 0}</div>
              <div className="desc">Supported</div>
            </div>
            <div className="stat">
              <div className="num" style={{ color: '#ef4444' }}>{factCheck.claims_contradicted || 0}</div>
              <div className="desc">Contradicted</div>
            </div>
            <div className="stat">
              <div className="num">{result.processing_time_ms?.toFixed(0) || '—'}ms</div>
              <div className="desc">Analysis time</div>
            </div>
          </div>
        </>
      )}

      {/* ── Tab: Fact Check Claims ── */}
      {activeTab === 'fact-check' && (
        <div className="section">
          {claimResults.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
              No verifiable claims were extracted from this text.
            </p>
          ) : (
            claimResults.map((cr, i) => (
              <div key={i} className="claim-item">
                <span className={`claim-verdict-badge ${CLAIM_BADGE[cr.verdict] || 'badge-not_found'}`}>
                  {cr.verdict}
                </span>
                <div>
                  <div className="claim-text">"{cr.claim?.slice(0, 150)}"</div>
                  {cr.fact_check_rating && (
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      Fact-checker verdict: <strong>{cr.fact_check_rating}</strong>
                    </div>
                  )}
                  {cr.best_evidence_url && (
                    <a
                      href={cr.best_evidence_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      style={{ fontSize: '0.75rem', color: 'var(--accent-light)', marginTop: 4, display: 'block' }}
                    >
                      Source ↗
                    </a>
                  )}
                </div>
              </div>
            ))
          )}

          {evidenceUrls.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <div className="section-title">📎 Evidence Sources</div>
              {evidenceUrls.slice(0, 4).map((url, i) => (
                <a
                  key={i}
                  href={url}
                  target="_blank"
                  rel="noopener noreferrer"
                  style={{
                    display: 'block',
                    fontSize: '0.78rem',
                    color: 'var(--accent-light)',
                    padding: '4px 0',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {url}
                </a>
              ))}
            </div>
          )}
        </div>
      )}

      {/* ── Tab: Explanation ── */}
      {activeTab === 'explanation' && (
        <div className="section">
          <div className="explanation-text">{result.explanation}</div>
        </div>
      )}
    </div>
  );
}

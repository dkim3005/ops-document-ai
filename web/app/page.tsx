"use client";

import { useEffect, useState } from "react";

// ── Types ─────────────────────────────────────────────────────────────────────

interface Sample {
  id: string;
  label: string;
  text: string;
}

interface Field {
  field: string;
  value: string;
  confidence: number;
}

interface Validation {
  name: string;
  passed: boolean;
  detail: string;
}

interface Extraction {
  fields: Field[];
  summary: {
    fields_extracted: number;
    fields_expected: number;
    completeness: number;
    avg_confidence: number;
  };
  validations: Validation[];
}

interface SopResult {
  id: string;
  title: string;
  content: string;
  relevance: number;
}

// ── Extract panel ─────────────────────────────────────────────────────────────

function ExtractPanel() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [text, setText] = useState("");
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [result, setResult] = useState<Extraction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/samples")
      .then((r) => r.json())
      .then((d: Sample[]) => {
        setSamples(d);
        if (d.length) {
          setText(d[0].text);
          setActiveSample(d[0].id);
        }
      })
      .catch(() => setError("Could not load samples"));
  }, []);

  const extract = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await fetch("/api/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setResult(await res.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Extraction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div className="panel">
        <div className="panel-title">Trade Confirmation</div>
        <div className="chips">
          {samples.map((s) => (
            <button
              key={s.id}
              className={`chip${activeSample === s.id ? " active" : ""}`}
              onClick={() => {
                setText(s.text);
                setActiveSample(s.id);
                setResult(null);
              }}
            >
              {s.label}
            </button>
          ))}
        </div>
        <textarea
          value={text}
          onChange={(e) => {
            setText(e.target.value);
            setActiveSample(null);
          }}
          placeholder="Paste a broker trade confirmation…"
        />
        <button className="run-btn" onClick={extract} disabled={loading || !text.trim()}>
          {loading ? "Extracting…" : "Extract Fields"}
        </button>
      </div>

      {error && <div className="error-strip">{error}</div>}

      {result && (
        <div className="panel">
          <div className="panel-title">Extracted Fields</div>
          <div className="ex-summary">
            <div className="ex-stat">
              <div className="ex-stat-label">Fields Captured</div>
              <div className="ex-stat-value">
                {result.summary.fields_extracted}/{result.summary.fields_expected}
              </div>
            </div>
            <div className="ex-stat">
              <div className="ex-stat-label">Completeness</div>
              <div className="ex-stat-value">
                {(result.summary.completeness * 100).toFixed(0)}%
              </div>
            </div>
            <div className="ex-stat">
              <div className="ex-stat-label">Avg Confidence</div>
              <div className="ex-stat-value">
                {(result.summary.avg_confidence * 100).toFixed(0)}%
              </div>
            </div>
          </div>

          <table>
            <thead>
              <tr>
                <th>Field</th>
                <th>Value</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>
              {result.fields.map((f) => (
                <tr key={f.field}>
                  <td className="field-name">{f.field}</td>
                  <td className="field-value">{f.value}</td>
                  <td>
                    <div className="conf-wrap">
                      <div className="conf-track">
                        <div
                          className="conf-fill"
                          style={{ width: `${f.confidence * 100}%` }}
                        />
                      </div>
                      <span className="conf-num">
                        {(f.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {result.validations.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <div className="panel-title">Validation Checks</div>
              {result.validations.map((v) => (
                <div className="valid-row" key={v.name}>
                  <span
                    className={`valid-mark ${
                      v.passed ? "valid-pass" : "valid-fail"
                    }`}
                  >
                    {v.passed ? "✓" : "✗"}
                  </span>
                  <span>{v.name}</span>
                  <span className="valid-detail">— {v.detail}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </>
  );
}

// ── SOP assistant panel ───────────────────────────────────────────────────────

const EXAMPLE_QS = [
  "What do I do when a trade fails to settle?",
  "How is the daily NAV reconciled?",
  "Who can approve an outgoing wire?",
  "How are dividends processed?",
];

function SopPanel() {
  const [question, setQuestion] = useState("");
  const [results, setResults] = useState<SopResult[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const ask = async (q: string) => {
    const query = q.trim();
    if (!query) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: query }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setResults(data.results);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div className="panel">
        <div className="panel-title">Operations SOP Assistant</div>
        <div className="ask-row">
          <input
            type="text"
            value={question}
            placeholder="Ask about an operations procedure…"
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && ask(question)}
          />
          <button
            className="run-btn"
            onClick={() => ask(question)}
            disabled={loading || !question.trim()}
          >
            {loading ? "…" : "Ask"}
          </button>
        </div>
        <div className="chips" style={{ marginTop: 14, marginBottom: 0 }}>
          {EXAMPLE_QS.map((q) => (
            <button
              key={q}
              className="chip"
              onClick={() => {
                setQuestion(q);
                ask(q);
              }}
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="error-strip">{error}</div>}

      {results && (
        <div className="panel">
          <div className="panel-title">Matched Procedures</div>
          {results.map((r, i) => (
            <div key={r.id} className={`sop-result${i === 0 ? " sop-top" : ""}`}>
              <div className="sop-head">
                <span className="sop-title">
                  <span className="sop-id">{r.id}</span> · {r.title}
                </span>
                <span className="sop-rel">relevance {r.relevance.toFixed(3)}</span>
              </div>
              <div className="sop-content">{r.content}</div>
            </div>
          ))}
        </div>
      )}

      {!results && !error && (
        <div className="empty-hint">
          Retrieval runs a TF-IDF cosine match over the operations knowledge base.
        </div>
      )}
    </>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function HomePage() {
  const [tab, setTab] = useState<"extract" | "sop">("extract");

  return (
    <>
      <div className="page-header">
        <span className="eyebrow">Investment Operations</span>
        <h1 className="page-title">Ops Document AI</h1>
        <p className="page-sub">
          Structured extraction from trade confirmations and a retrieval
          assistant over the operations procedure knowledge base.
        </p>
      </div>

      <div className="tabs">
        <button
          className={`tab-btn${tab === "extract" ? " active" : ""}`}
          onClick={() => setTab("extract")}
        >
          Document Extraction
        </button>
        <button
          className={`tab-btn${tab === "sop" ? " active" : ""}`}
          onClick={() => setTab("sop")}
        >
          SOP Assistant
        </button>
      </div>

      {tab === "extract" ? <ExtractPanel /> : <SopPanel />}

      <div className="footer">
        <span>Ops Document AI · extraction + retrieval</span>
        <span>FastAPI · Next.js · djkimlab.com</span>
      </div>
    </>
  );
}

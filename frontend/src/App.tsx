import { FormEvent, useEffect, useState } from "react";

interface FlaggedSpan {
  text: string;
  reason: string;
  start_char?: number;
  end_char?: number;
  check?: string;
}

interface EvidenceChunk {
  source_name?: string;
  file_type?: string;
  page?: number | null;
  row_num?: number | null;
  text: string;
  retrieval_score?: number;
}

interface ClaimResult {
  claim_id: string;
  text: string;
  claim_type: string;
  status: string;
  evidence?: EvidenceChunk[];
  source?: string;
  explanation?: string;
  suggested_correction?: string;
}

interface VerifyResponse {
  reliability_score: number;
  hallucination_probability: number;
  verdict: string;
  recommendation: string;
  verifiability: string;
  calibrated: boolean;
  latency_ms: number;
  report_id: string;
  flagged_spans: FlaggedSpan[];
  claims: ClaimResult[];
}

interface AskResponse {
  question: string;
  answer: string;
  abstained: boolean;
  mode: string;
  evidence: EvidenceChunk[];
  sql_query?: string | null;
  sql_rows?: Record<string, unknown>[] | null;
  verification: VerifyResponse;
}

interface SourceRecord {
  id: string;
  original_filename: string;
  file_type: string;
  content_hash: string;
  trust_tier: string;
  chunk_count: number;
  created_at: string;
}

interface ReviewItem {
  id: string;
  report_id: string;
  workspace_id: string;
  verdict: string;
  recommendation: string;
  reliability_score: number;
  status: string;
  reviewer_notes?: string | null;
  edited_response?: string | null;
  created_at: string;
}

const API_BASE = "/api/v1";

function EvidenceSplitView({ result }: { result: VerifyResponse }) {
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(
    result.claims[0]?.claim_id ?? null
  );

  useEffect(() => {
    setSelectedClaimId(result.claims[0]?.claim_id ?? null);
  }, [result.report_id]);

  const activeClaim = result.claims.find((c) => c.claim_id === selectedClaimId) ?? result.claims[0];

  return (
    <div className="split-grid" style={{ marginTop: 16 }}>
      <div>
        <h4>Claims (click to inspect evidence)</h4>
        {result.claims.map((c) => (
          <button
            type="button"
            key={c.claim_id}
            onClick={() => setSelectedClaimId(c.claim_id)}
            className={`claim-chip claim-${c.status} ${
              activeClaim?.claim_id === c.claim_id ? "selected" : ""
            }`}
          >
            <div style={{ fontWeight: 700, fontSize: "0.8rem" }}>
              {c.status} · {c.claim_type}
            </div>
            <div>{c.text}</div>
            {c.explanation && <div className="subtitle">{c.explanation}</div>}
            {c.suggested_correction && (
              <div style={{ color: "#15803d", fontSize: "0.85rem", fontWeight: 600 }}>
                Suggested correction: {c.suggested_correction}
              </div>
            )}
          </button>
        ))}
      </div>
      <div>
        <h4>Matched Source Evidence</h4>
        {!activeClaim || !activeClaim.evidence || activeClaim.evidence.length === 0 ? (
          <p className="subtitle">No matching evidence retrieved for this claim.</p>
        ) : (
          activeClaim.evidence.map((ev, idx) => (
            <div key={idx} className={`evidence-card ${idx === 0 ? "highlight" : ""}`}>
              <div style={{ fontWeight: 700, fontSize: "0.82rem", marginBottom: 4 }}>
                {ev.source_name || "source"}{" "}
                {ev.page ? `· Page ${ev.page}` : ev.row_num ? `· Row ${ev.row_num}` : ""}
                {ev.retrieval_score !== undefined ? ` · score ${ev.retrieval_score}` : ""}
              </div>
              <div>{ev.text}</div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<"ask" | "verify" | "reviews" | "sources">("ask");
  const [workspaceId, setWorkspaceId] = useState("default");

  // Ask state
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);
  const [askError, setAskError] = useState<string | null>(null);

  // Verify state
  const [responseText, setResponseText] = useState("There are 3 students.");
  const [sourceContext, setSourceContext] = useState("Semester 3. Total students: 60.");
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<VerifyResponse | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  // Reviews state
  const [reviews, setReviews] = useState<ReviewItem[]>([]);
  const [reviewNotes, setReviewNotes] = useState<Record<string, string>>({});
  const [reviewEdits, setReviewEdits] = useState<Record<string, string>>({});

  // Sources state
  const [sources, setSources] = useState<SourceRecord[]>([]);
  const [trustTier, setTrustTier] = useState("standard");
  const [uploading, setUploading] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);

  async function loadSources() {
    const res = await fetch(`${API_BASE}/sources?workspace_id=${encodeURIComponent(workspaceId)}`);
    if (res.ok) {
      const data = await res.json();
      setSources(data.sources || []);
    }
  }

  async function loadReviews() {
    const res = await fetch(`${API_BASE}/reviews?workspace_id=${encodeURIComponent(workspaceId)}`);
    if (res.ok) {
      const data = await res.json();
      setReviews(data.reviews || []);
    }
  }

  useEffect(() => {
    if (tab === "sources") void loadSources();
    if (tab === "reviews") void loadReviews();
  }, [tab, workspaceId]);

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    setAsking(true);
    setAskError(null);
    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, workspace_id: workspaceId }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setAskResult(await res.json());
    } catch (err) {
      setAskError(err instanceof Error ? err.message : "Ask failed");
    } finally {
      setAsking(false);
    }
  }

  async function handleVerify(e: FormEvent) {
    e.preventDefault();
    setVerifying(true);
    setVerifyError(null);
    try {
      const ctxLines = sourceContext
        .split("\n---\n")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await fetch(`${API_BASE}/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          response_text: responseText,
          source_context: ctxLines.length > 0 ? ctxLines : undefined,
          workspace_id: workspaceId,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setVerifyResult(await res.json());
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : "Verification failed");
    } finally {
      setVerifying(false);
    }
  }

  async function handleReviewDecision(id: string, decision: "approved" | "edited" | "rejected") {
    await fetch(`${API_BASE}/reviews/${id}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        notes: reviewNotes[id] || undefined,
        edited_response: decision === "edited" ? reviewEdits[id] || undefined : undefined,
      }),
    });
    await loadReviews();
  }

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const input = form.elements.namedItem("file") as HTMLInputElement;
    const file = input?.files?.[0];
    if (!file) return;

    setUploading(true);
    setSourceError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("workspace_id", workspaceId);
      fd.append("trust_tier", trustTier);
      const res = await fetch(`${API_BASE}/sources`, { method: "POST", body: fd });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP ${res.status}`);
      }
      input.value = "";
      await loadSources();
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(id: string) {
    await fetch(`${API_BASE}/sources/${id}?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "DELETE",
    });
    await loadSources();
  }

  return (
    <div className="container">
      <div className="header">
        <div>
          <h1>SatyaCheck</h1>
          <div className="subtitle">Offline AI Verification &amp; Local Knowledge Base</div>
        </div>
        <div style={{ width: 200 }}>
          <label htmlFor="ws-input">Workspace</label>
          <input
            id="ws-input"
            type="text"
            value={workspaceId}
            onChange={(e) => setWorkspaceId(e.target.value)}
            style={{ marginBottom: 0 }}
          />
        </div>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === "ask" ? "active" : ""}`} onClick={() => setTab("ask")}>
          Ask Local Data
        </button>
        <button className={`tab-btn ${tab === "verify" ? "active" : ""}`} onClick={() => setTab("verify")}>
          Verify &amp; Evidence
        </button>
        <button className={`tab-btn ${tab === "reviews" ? "active" : ""}`} onClick={() => setTab("reviews")}>
          Review Queue
        </button>
        <button className={`tab-btn ${tab === "sources" ? "active" : ""}`} onClick={() => setTab("sources")}>
          Sources
        </button>
      </div>

      {tab === "ask" && (
        <>
          <form className="card" onSubmit={handleAsk}>
            <label htmlFor="ask-q">Ask a question from your uploaded documents or CSV/SQLite tables</label>
            <input
              id="ask-q"
              type="text"
              placeholder="e.g., How many students are in Semester 3?"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              required
            />
            <button className="btn" type="submit" disabled={asking}>
              {asking ? "Thinking & Verifying..." : "Ask & Verify"}
            </button>
            {askError && <p style={{ color: "#dc2626" }}>{askError}</p>}
          </form>

          {askResult && (
            <div className="card">
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", marginBottom: 10 }}>
                <span
                  className={`badge ${
                    askResult.verification.recommendation === "ACCEPT"
                      ? "badge-ok"
                      : askResult.verification.recommendation === "REJECT"
                      ? "badge-err"
                      : "badge-warn"
                  }`}
                >
                  {askResult.verification.recommendation}
                </span>
                <span className="badge badge-ok">mode: {askResult.mode}</span>
                <span
                  className={`badge ${
                    askResult.verification.recommendation === "ACCEPT"
                      ? "badge-ok"
                      : askResult.verification.recommendation === "REJECT"
                      ? "badge-err"
                      : "badge-warn"
                  }`}
                >
                  Reliability: {(askResult.verification.reliability_score * 100).toFixed(1)}% ({askResult.verification.verdict})
                </span>
                {!askResult.verification.calibrated && <span className="badge badge-warn">Uncalibrated</span>}
              </div>
              <h3>Answer</h3>
              <p>{askResult.answer}</p>
              {askResult.sql_query && (
                <div>
                  <pre style={{ background: "#0f172a", color: "#f8fafc", padding: 12, borderRadius: 8 }}>
                    {askResult.sql_query}
                  </pre>
                  {askResult.sql_rows && askResult.sql_rows.length > 0 && (
                    <pre style={{ background: "#f1f5f9", color: "#0f172a", padding: 10, borderRadius: 8, fontSize: "0.85rem" }}>
                      {JSON.stringify(askResult.sql_rows, null, 2)}
                    </pre>
                  )}
                </div>
              )}
              <EvidenceSplitView result={askResult.verification} />
            </div>
          )}
        </>
      )}

      {tab === "verify" && (
        <>
          <form className="card" onSubmit={handleVerify}>
            <label htmlFor="resp-text">AI Response to Verify</label>
            <textarea
              id="resp-text"
              rows={4}
              value={responseText}
              onChange={(e) => setResponseText(e.target.value)}
              required
            />
            <label htmlFor="src-ctx">
              Source Context (optional — leave blank to search uploaded workspace sources; separate passages with ---)
            </label>
            <textarea
              id="src-ctx"
              rows={4}
              value={sourceContext}
              onChange={(e) => setSourceContext(e.target.value)}
            />
            <button className="btn" type="submit" disabled={verifying}>
              {verifying ? "Verifying..." : "Verify Response"}
            </button>
            {verifyError && <p style={{ color: "#dc2626" }}>{verifyError}</p>}
          </form>

          {verifyResult && (
            <div className="card">
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 12 }}>
                <span
                  className={`badge ${
                    verifyResult.recommendation === "ACCEPT"
                      ? "badge-ok"
                      : verifyResult.recommendation === "REJECT"
                      ? "badge-err"
                      : "badge-warn"
                  }`}
                >
                  {verifyResult.recommendation}
                </span>
                {!verifyResult.calibrated && <span className="badge badge-warn">Uncalibrated</span>}
                <span className="subtitle">
                  {verifyResult.latency_ms} ms · Report {verifyResult.report_id.slice(0, 8)}
                </span>
              </div>

              <div className="metrics">
                <div className="metric-box">
                  <div className="metric-label">Reliability</div>
                  <div className="metric-value">{(verifyResult.reliability_score * 100).toFixed(1)}%</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Hallucination Prob</div>
                  <div className="metric-value">
                    {(verifyResult.hallucination_probability * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Verdict</div>
                  <div className="metric-value">{verifyResult.verdict}</div>
                </div>
                <div className="metric-box">
                  <div className="metric-label">Verifiability</div>
                  <div className="metric-value">{verifyResult.verifiability}</div>
                </div>
              </div>

              {verifyResult.flagged_spans.length > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <h4>Flagged Spans ({verifyResult.flagged_spans.length})</h4>
                  {verifyResult.flagged_spans.map((fs, i) => (
                    <div key={i} className="flag-item">
                      <strong>“{fs.text}”</strong>
                      <div className="subtitle">{fs.reason}</div>
                    </div>
                  ))}
                </div>
              )}

              <EvidenceSplitView result={verifyResult} />
            </div>
          )}
        </>
      )}

      {tab === "reviews" && (
        <div className="card">
          <h3>Human Review Queue ({reviews.length})</h3>
          {reviews.length === 0 ? (
            <p className="subtitle">No items in the review queue for this workspace.</p>
          ) : (
            reviews.map((r) => (
              <div key={r.id} className="evidence-card">
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                  <strong>
                    Report {r.report_id.slice(0, 8)} · {r.verdict} ({(r.reliability_score * 100).toFixed(1)}%)
                  </strong>
                  <span className="badge badge-warn">{r.status}</span>
                </div>
                <input
                  type="text"
                  placeholder="Reviewer notes..."
                  value={reviewNotes[r.id] || ""}
                  onChange={(e) => setReviewNotes({ ...reviewNotes, [r.id]: e.target.value })}
                />
                <input
                  type="text"
                  placeholder="Optional edited response..."
                  value={reviewEdits[r.id] || ""}
                  onChange={(e) => setReviewEdits({ ...reviewEdits, [r.id]: e.target.value })}
                />
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="btn" onClick={() => handleReviewDecision(r.id, "approved")}>
                    Approve
                  </button>
                  <button className="btn" onClick={() => handleReviewDecision(r.id, "edited")}>
                    Save Edit
                  </button>
                  <button className="btn btn-danger" onClick={() => handleReviewDecision(r.id, "rejected")}>
                    Reject
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {tab === "sources" && (
        <>
          <form className="card" onSubmit={handleUpload}>
            <label htmlFor="file-upload">Upload Document (PDF, TXT, DOCX, CSV)</label>
            <input id="file-upload" name="file" type="file" accept=".pdf,.txt,.docx,.csv" required />
            <label htmlFor="trust-tier">Trust Tier</label>
            <select id="trust-tier" value={trustTier} onChange={(e) => setTrustTier(e.target.value)}>
              <option value="verified">verified (1.0)</option>
              <option value="standard">standard (0.75)</option>
              <option value="unverified">unverified (0.40)</option>
            </select>
            <button className="btn" type="submit" disabled={uploading}>
              {uploading ? "Uploading..." : "Upload & Index"}
            </button>
            {sourceError && <p style={{ color: "#dc2626" }}>{sourceError}</p>}
          </form>

          <div className="card">
            <h3>Workspace Sources ({sources.length})</h3>
            {sources.length === 0 ? (
              <p className="subtitle">No sources uploaded in this workspace.</p>
            ) : (
              sources.map((s) => (
                <div
                  key={s.id}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    padding: "10px 0",
                    borderBottom: "1px solid #e2e8f0",
                  }}
                >
                  <div>
                    <strong>{s.original_filename}</strong> ({s.file_type}) · {s.chunk_count} chunks ·{" "}
                    <span className="badge badge-ok">{s.trust_tier}</span>
                    <div className="subtitle">SHA-256: {s.content_hash.slice(0, 12)}...</div>
                  </div>
                  <button className="btn btn-danger" onClick={() => handleDelete(s.id)}>
                    Delete
                  </button>
                </div>
              ))
            )}
          </div>
        </>
      )}
    </div>
  );
}

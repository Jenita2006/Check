import { FormEvent, useEffect, useState } from "react";

interface FlaggedSpan {
  text: string;
  reason: string;
  start_char?: number;
  end_char?: number;
  check?: string;
}

interface ClaimResult {
  claim_id: string;
  text: string;
  claim_type: string;
  status: string;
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

interface SourceRecord {
  id: string;
  original_filename: string;
  file_type: string;
  content_hash: string;
  trust_tier: string;
  chunk_count: number;
  created_at: string;
}

const API_BASE = "/api/v1";

export default function App() {
  const [tab, setTab] = useState<"verify" | "sources">("verify");
  const [workspaceId, setWorkspaceId] = useState("default");

  // Verify state
  const [responseText, setResponseText] = useState("There are 3 students.");
  const [sourceContext, setSourceContext] = useState("Semester 3. Total students: 60.");
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<VerifyResponse | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  // Sources state
  const [sources, setSources] = useState<SourceRecord[]>([]);
  const [trustTier, setTrustTier] = useState("standard");
  const [uploading, setUploading] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);

  async function loadSources() {
    try {
      const res = await fetch(`${API_BASE}/sources?workspace_id=${encodeURIComponent(workspaceId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setSources(data.sources || []);
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : "Failed to load sources");
    }
  }

  useEffect(() => {
    if (tab === "sources") {
      void loadSources();
    }
  }, [tab, workspaceId]);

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
      const data: VerifyResponse = await res.json();
      setVerifyResult(data);
    } catch (err) {
      setVerifyError(err instanceof Error ? err.message : "Verification failed");
    } finally {
      setVerifying(false);
    }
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
        <button
          className={`tab-btn ${tab === "verify" ? "active" : ""}`}
          onClick={() => setTab("verify")}
        >
          Verify Response
        </button>
        <button
          className={`tab-btn ${tab === "sources" ? "active" : ""}`}
          onClick={() => setTab("sources")}
        >
          Sources
        </button>
      </div>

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

              <h3>Flagged Spans ({verifyResult.flagged_spans.length})</h3>
              {verifyResult.flagged_spans.length === 0 ? (
                <p className="subtitle">No spans flagged.</p>
              ) : (
                verifyResult.flagged_spans.map((f, i) => (
                  <div className="flag-item" key={i}>
                    <strong>{f.text}</strong>
                    <div>{f.reason}</div>
                  </div>
                ))
              )}

              <h3>Claims ({verifyResult.claims.length})</h3>
              {verifyResult.claims.map((c) => (
                <div key={c.claim_id} style={{ marginBottom: 8 }}>
                  <strong>[{c.status}]</strong> ({c.claim_type}) {c.text}
                  {c.suggested_correction && (
                    <div className="subtitle">Suggested correction: {c.suggested_correction}</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </>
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

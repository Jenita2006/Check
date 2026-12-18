# SatyaCheck — One-Page Approach Summary

**Problem:** AI assistants in education and enterprise frequently fabricate numbers, invert negations, and invent citations while sounding confident. Existing Q&A prototypes (like `local-ai-qa-mvp`) compound this by equating retrieval similarity or isolated number presence with truth.

**Solution:** SatyaCheck unifies **P2 (Hallucination Detection & Reliability Scoring)** and **P7 (Offline Local Document & Database Q&A)** around one shared, 100% offline **Verification Engine**.

**Architecture:**
1. **Workspace-Isolated Ingestion:** PDF, TXT, DOCX, and CSV files are sanitized, SHA-256 hashed, chunked into ~200-token overlapping windows with page/row/character provenance, and CSVs are also loaded into per-workspace SQLite tables.
2. **Hybrid Retrieval + Reranking:** Combines FAISS (`bge-small-en-v1.5`) and BM25 via RRF, followed by CrossEncoder (`ms-marco-MiniLM-L6-v2`) reranking.
3. **Multi-Check Verification:** Splits responses into typed atomic claims (`factual`, `inference`, `opinion`, `assumption`) and runs batched NLI (`nli-deberta-v3-base`), token-level span detection (`lettucedect-base-modernbert-en-v1`), clause-scoped number/date/negation rules, intra-response self-contradiction checks, and offline citation verification.
**Evaluation & Limitations:**
- Official organiser dataset/harness: **not yet received**.
- On `1,780` unused `RAGTruth` test rows (`Data2txt` + `QA`, no `Summary` rows), SatyaCheck achieved **Precision `0.7643` `[0.7337, 0.7924]`**, **Recall `0.8444` `[0.8162, 0.8689]`**, **F1 `0.8024` `[0.7783, 0.8235]`**, **FPR `0.1793` `[0.1573, 0.2036]`**, `p95 = 5.39s`. Limitations: `QA` precision is `0.4937`, ModernBERT is not fine-tuned locally, and inputs >`4.6k` chars hit the `7.5s` wall-clock budget in CPU Docker (`p95 = 9.363s`, `max = 10.811s`), returning partial `HUMAN_REVIEW`.

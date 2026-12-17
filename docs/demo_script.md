# SatyaCheck — 3–5 Minute Demo Script

1. **[0:00–0:45] Problem & Offline Guarantee:** Show `GET /api/v1/health` (`offline_mode: true`, local models loaded, zero external API calls). Explain how `local-ai-qa-mvp` previously scored `"There are 3 students."` at 95/100 against `"Semester 3. Total students: 60."`.
2. **[0:45–1:45] Verify & Evidence View (P2):** In the **Verify & Evidence** tab, run `"There are 3 students."` against `"Semester 3. Total students: 60."`. Show `CONTRADICTED`, `reliability_score <= 0.35`, `suggested_correction: "60"`, and the split-screen claim-to-evidence highlight.
3. **[1:45–2:30] Citations & Self-Contradiction:** Run a response with a fabricated citation `(Smith, 2024)` and an internal contradiction; show template explanations and `REJECT` / `HUMAN_REVIEW`.
4. **[2:30–3:30] Local Document & SQL Q&A (P7):** Upload a course document and `students.csv` in **Sources**. Ask `"How many rows in students?"` in **Ask Local Data** to show read-only `sqlglot`-validated SQL + verified answer. Ask an unanswerable question to show abstention + **Knowledge Gap** logging.
5. **[3:30–4:30] LMS Gate, Review Queue & Evidence Passport:** Show `POST /api/v1/lms/gate` blocking unverified content, an educator approving/editing in **Review Queue**, and exporting the **Evidence Passport** JSON.

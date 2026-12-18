# Organiser Benchmark & Evaluation Harness

Place the official organiser dataset JSONL file here as `benchmark.jsonl` (or any `*.jsonl` file) with the following schema per line:

```json
{
  "id": "sample_001",
  "doc_id": "source_doc_1",
  "response_text": "AI-generated response text to verify.",
  "source_context": ["Trusted reference passage 1."],
  "is_hallucinated": false
}
```

Then run the evaluation harness:
```bash
PYTHONPATH=backend .venv/bin/python ml/eval/run.py --dataset ml/data/organiser/benchmark.jsonl --output ml/eval/official_report.json
```

Or evaluate against a running server via `satya_tools/evaluate.py`:
```bash
python3 satya_tools/evaluate.py ml/data/organiser/benchmark.jsonl --url http://localhost:8000 --out ml/eval/official_report.md
```

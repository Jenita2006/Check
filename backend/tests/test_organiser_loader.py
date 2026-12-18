import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.data.loaders import load_jsonl


def test_organiser_jsonl_loader_with_fake_file(tmp_path: Path) -> None:
    fake_file = tmp_path / "organiser_sample.jsonl"
    rows = [
        {
            "id": "org_1",
            "doc_id": "doc_a",
            "response_text": "There are 60 students.",
            "source_context": ["Total students: 60."],
            "is_hallucinated": False,
        },
        {
            "id": "org_2",
            "doc_id": "doc_b",
            "response_text": "There are 3 students.",
            "source_context": ["Total students: 60."],
            "is_hallucinated": True,
        },
    ]
    fake_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_jsonl(fake_file, dataset_source="organiser_fake")
    assert len(loaded) == 2
    assert loaded[0].example_id == "org_1"
    assert loaded[0].is_hallucinated is False
    assert loaded[1].doc_id == "doc_b"
    assert loaded[1].is_hallucinated is True

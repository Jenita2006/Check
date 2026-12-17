import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.verify import ClaimResult
from app.services.scoring.calibrator import load_calibrator
from app.services.scoring.scorer import compute_scores
from ml.train.calibrate_scorer import train_and_save_calibrator
from ml.train.synthetic_perturbations import generate_samples, split_by_doc_id


def test_doc_split_prevents_leakage() -> None:
    samples = generate_samples()
    train, dev, test = split_by_doc_id(samples)
    train_docs = {s.doc_id for s in train}
    dev_docs = {s.doc_id for s in dev}
    test_docs = {s.doc_id for s in test}
    assert train_docs.isdisjoint(dev_docs)
    assert train_docs.isdisjoint(test_docs)
    assert dev_docs.isdisjoint(test_docs)


def test_calibrated_scorer_roundtrip(tmp_path: Path) -> None:
    dev_X = [
        [1.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.90],
        [1.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.80],
        [1.0, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.85],
        [0.0, 1.0, 0.0, 0.0, 0.92, 0.4, 1.0, 0.0, 0.85],
        [0.0, 0.0, 1.0, 0.0, 0.20, 0.5, 1.0, 0.0, 0.60],
        [0.0, 1.0, 0.0, 0.0, 0.95, 0.2, 0.0, 1.0, 0.70],
    ]
    dev_y = [0, 0, 0, 1, 1, 1]
    train_and_save_calibrator(dev_X, dev_y, tmp_path / "calibrator.joblib")

    cal = load_calibrator(tmp_path)
    assert cal is not None

    sup_claim = ClaimResult(
        claim_id="c1",
        text="There are 60 students.",
        start_char=0,
        end_char=22,
        claim_type="factual",
        status="SUPPORTED",
    )
    out = compute_scores([sup_claim], retrieval_quality=0.9, calibrated_model=cal)
    assert out.calibrated is True
    assert 0.0 <= out.reliability_score <= 1.0

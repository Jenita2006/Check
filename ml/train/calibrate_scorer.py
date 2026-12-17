#!/usr/bin/env python3
"""Train & calibrate the LogisticRegression reliability scorer on dev features."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression


def train_and_save_calibrator(
    features: Sequence[Sequence[float]],
    labels: Sequence[int],
    output_path: Path,
) -> Path:
    """Fit LogisticRegression + sigmoid calibration and save with joblib."""
    X = np.asarray(features, dtype="float64")
    y = np.asarray(labels, dtype="int64")
    if len(X) < 6:
        raise ValueError("Need at least 6 dev examples to fit 3-fold calibrated scorer")

    base = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    calibrator = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    calibrator.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit calibrated logistic regression scorer.")
    parser.add_argument("--output", type=Path, default=Path("models/calibrator.joblib"))
    args = parser.parse_args()

    # Representative dev feature vectors:
    # [share_sup, share_con, share_unsup, share_unver, max_contra, span_cov, rule_fail, cit_fail, ret_q]
    dev_X = [
        [1.0, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.90],
        [1.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.80],
        [0.8, 0.0, 0.2, 0.0, 0.10, 0.05, 0.0, 0.0, 0.75],
        [1.0, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.85],
        [0.0, 1.0, 0.0, 0.0, 0.92, 0.4, 1.0, 0.0, 0.85],
        [0.0, 0.0, 1.0, 0.0, 0.20, 0.5, 1.0, 0.0, 0.60],
        [0.5, 0.5, 0.0, 0.0, 0.85, 0.3, 0.5, 0.0, 0.75],
        [0.0, 1.0, 0.0, 0.0, 0.95, 0.2, 0.0, 1.0, 0.70],
    ]
    dev_y = [0, 0, 0, 0, 1, 1, 1, 1]
    out = train_and_save_calibrator(dev_X, dev_y, args.output)
    print(f"Saved calibrated scorer to {out}")


if __name__ == "__main__":
    main()

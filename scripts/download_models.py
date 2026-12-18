#!/usr/bin/env python3
"""Offline model download script for SatyaCheck.

Run this ONCE while connected to the internet before disabling networking:
    python scripts/download_models.py
    python scripts/download_models.py --include-llm

All downloaded models are stored under ./models/ with a manifest.json recording
exact commit SHAs and licenses so runtime execution works 100% offline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

IGNORE_PATTERNS = [
    "*.h5",
    "*.ot",
    "*.msgpack",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "onnx/*",
    "*.onnx",
    "*.onnx_data",
    "openvino/*",
]

MODELS_SPEC = [
    {
        "key": "embeddings",
        "repo_id": "BAAI/bge-small-en-v1.5",
        "license": "MIT",
        "purpose": "Dense passage & claim embeddings",
    },
    {
        "key": "reranker",
        "repo_id": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "license": "Apache-2.0",
        "purpose": "Top-K passage reranking",
    },
    {
        "key": "nli",
        "repo_id": "cross-encoder/nli-deberta-v3-base",
        "license": "Apache-2.0",
        "purpose": "Contradiction & entailment (NLI)",
    },
    {
        "key": "span_detector",
        "repo_id": "KRLabsOrg/lettucedect-base-modernbert-en-v1",
        "license": "MIT",
        "purpose": "Token-level unsupported span detection",
    },
]

LLM_SPEC = {
    "4b": {
        "repo_id": "unsloth/Qwen3.5-4B-GGUF",
        "filename": "Qwen3.5-4B-Q4_K_M.gguf",
        "license": "Apache-2.0",
    },
    "2b": {
        "repo_id": "unsloth/Qwen3.5-2B-GGUF",
        "filename": "Qwen3.5-2B-Q4_K_M.gguf",
        "license": "Apache-2.0",
    },
}


def download_all(
    models_dir: Path,
    include_llm: bool = False,
    llm_size: str = "4b",
) -> Path:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    models_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    manifest: dict[str, object] = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "models": {},
    }

    def _with_retries(fn, label: str, attempts: int = 3):
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except Exception as exc:
                if attempt == attempts:
                    raise
                print(f"Retry {attempt}/{attempts - 1} for {label} after error: {exc}")
                time.sleep(2 * attempt)

    for spec in MODELS_SPEC:
        repo_id = spec["repo_id"]
        slug = repo_id.replace("/", "__")
        target_dir = models_dir / slug
        info = api.model_info(repo_id=repo_id)
        sha = info.sha or "unknown"
        print(f"Downloading {repo_id} (rev={sha[:12]}, license={spec['license']}) -> {target_dir}")
        _with_retries(
            lambda: snapshot_download(
                repo_id=repo_id,
                revision=sha if sha != "unknown" else None,
                local_dir=str(target_dir),
                ignore_patterns=IGNORE_PATTERNS,
            ),
            repo_id,
        )
        manifest["models"][spec["key"]] = {  # type: ignore[index]
            "repo_id": repo_id,
            "revision": sha,
            "license": spec["license"],
            "local_path": str(target_dir),
        }

    if include_llm:
        llm = LLM_SPEC[llm_size]
        llm_dir = models_dir / "llm"
        llm_dir.mkdir(parents=True, exist_ok=True)
        info = api.model_info(repo_id=llm["repo_id"])
        sha = info.sha or "unknown"
        print(f"Downloading {llm['repo_id']}/{llm['filename']} -> {llm_dir}")
        downloaded_path = _with_retries(
            lambda: hf_hub_download(
                repo_id=llm["repo_id"],
                filename=llm["filename"],
                revision=sha if sha != "unknown" else None,
                local_dir=str(llm_dir),
            ),
            llm["filename"],
        )
        manifest["models"]["generator"] = {  # type: ignore[index]
            "repo_id": llm["repo_id"],
            "filename": llm["filename"],
            "revision": sha,
            "license": llm["license"],
            "local_path": str(downloaded_path),
        }

    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SatyaCheck models for offline use.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--include-llm", action="store_true", help="Also download Qwen3.5 GGUF Q4_K_M")
    parser.add_argument("--llm-size", choices=["2b", "4b"], default="4b")
    args = parser.parse_args()
    download_all(args.models_dir, include_llm=args.include_llm, llm_size=args.llm_size)


if __name__ == "__main__":
    main()

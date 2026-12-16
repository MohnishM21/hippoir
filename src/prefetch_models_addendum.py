"""Download the models needed by PROTOCOL_ADDENDUM_A.md before any run, with retries, into the project's own
git-ignored cache (.hf_cache/), and record the exact Hugging Face revision of each.

- New systems S8-S10: latest revision at download time (recorded).
- v1.0 models re-run for pooling (S4-S6): pinned to the v1.0 revisions in results/model_revisions.json.
ONNX, OpenVINO and duplicate weight formats are skipped.

The v1.0 code loads models by name, which resolves through the cache's `main` reference. A download pinned to a
commit does not write that reference, so for the pinned models it is set to the pinned v1.0 commit (pin_main).
Then the unchanged v1.0 code loads exactly the v1.0 revision with HF_HUB_OFFLINE=1.

python src/prefetch_models_addendum.py              -> results/model_revisions_addendum.json
python src/prefetch_models_addendum.py --pin-only   sets the `main` references only (offline, no download)
"""
import sys
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))  # before any Hugging Face import

from huggingface_hub import snapshot_download  # noqa: E402

from prefetch_models import fetch  # noqa: E402

SKIP = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot"]
V1 = json.loads((ROOT / "results" / "model_revisions.json").read_text())
MODELS = {  # model: (revision, ignore patterns)
    "naver/splade-cocondenser-ensembledistil": (None, SKIP),  # S8: only a pytorch_model.bin is published
    "Qwen/Qwen3-Embedding-0.6B": (None, SKIP),  # S9
    "Alibaba-NLP/gte-reranker-modernbert-base": (None, SKIP),  # S10
    "BAAI/bge-base-en-v1.5": (V1["BAAI/bge-base-en-v1.5"], SKIP + ["pytorch_model.bin"]),  # S4, S5, S6
    "cross-encoder/ms-marco-MiniLM-L-6-v2": (V1["cross-encoder/ms-marco-MiniLM-L-6-v2"], SKIP + ["pytorch_model.bin"]),  # S5
    "sentence-transformers/all-MiniLM-L6-v2": (V1["sentence-transformers/all-MiniLM-L6-v2"], SKIP + ["pytorch_model.bin"]),  # S3 (added 2026-12-16, user OK)
}
OUT = ROOT / "results" / "model_revisions_addendum.json"


def pin_main(m, rev):
    """Point the cache's `main` reference of model m at the pinned commit rev (which must already be cached)."""
    repo = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + m.replace("/", "--"))
    if not (repo / "snapshots" / rev).is_dir():
        raise SystemExit(f"{m}: revision {rev} is not in the cache")
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(rev, encoding="utf-8")
    print("main ->", rev[:7], m, flush=True)


def main():
    pinned = {m: rev for m, (rev, _) in MODELS.items() if rev}
    if "--pin-only" in sys.argv:
        for m, rev in pinned.items():
            pin_main(m, rev)
        return
    revs = {}
    for m, (rev, skip) in MODELS.items():
        path = fetch(lambda: snapshot_download(m, revision=rev, ignore_patterns=skip), m)
        revs[m] = Path(path).name  # snapshot folder name = commit hash
        print("ok", m, revs[m], flush=True)
        if rev:
            pin_main(m, rev)
    OUT.write_text(json.dumps(revs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Download every model the benchmark needs before the run, with retries (network failures
mid-run cost hours). Records the exact revision of each Hugging Face model."""
import json
import time
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5", "cross-encoder/ms-marco-MiniLM-L-6-v2"]
OUT = Path(__file__).resolve().parents[1] / "results" / "model_revisions.json"


def fetch(fn, label, tries=8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors
            print(f"{label}: attempt {i + 1} failed ({type(e).__name__}); retrying in {15 * (i + 1)} s", flush=True)
            time.sleep(15 * (i + 1))
    raise SystemExit(f"{label}: could not download after {tries} attempts")


def main():
    revs = {}
    for m in MODELS:
        path = fetch(lambda: snapshot_download(m), m)
        revs[m] = Path(path).name  # snapshot folder name = commit hash
        print("ok", m, revs[m], flush=True)
    import gensim.downloader as api

    fetch(lambda: api.load("word2vec-google-news-300", return_path=True), "word2vec-google-news-300")
    revs["word2vec-google-news-300"] = "gensim-data release"
    print("ok word2vec-google-news-300", flush=True)
    OUT.write_text(json.dumps(revs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

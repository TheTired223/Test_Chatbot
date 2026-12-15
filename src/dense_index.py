"""Persist reusable OpenAI chunk embeddings without storing credentials."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def embedding_text(chunk):
    return f"{chunk['source']}\n{chunk['section']}\n{chunk['text']}"


def fingerprint(chunk):
    return hashlib.sha256(embedding_text(chunk).encode()).hexdigest()


def embed(client, model, texts):
    result = client.embeddings.create(model=model, input=texts, encoding_format="float")
    return [record.embedding for record in sorted(result.data, key=lambda row: row.index)]


def refresh_index(client, model, chunks, path):
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    saved = old.get("vectors", {}) if old.get("model") == model else {}
    texts = {fingerprint(chunk): embedding_text(chunk) for chunk in chunks}
    missing = [key for key in texts if key not in saved]
    for start in range(0, len(missing), 64):
        batch = missing[start:start + 64]
        vectors = embed(client, model, [texts[key] for key in batch])
        saved.update(zip(batch, vectors, strict=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump({"model": model, "vectors": {key: saved[key] for key in texts}}, output, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(missing)


def load_vectors(path, model, chunks):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["model"] != model or any(fingerprint(c) not in saved["vectors"] for c in chunks):
        raise ValueError("Dense index is out of date. Run python -m src.dense_index.")
    matrix = np.asarray([saved["vectors"][fingerprint(c)] for c in chunks], dtype=float)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or np.any(norms == 0):
        raise ValueError("Dense index contains invalid vectors.")
    return matrix / norms


def main():
    import yaml
    from openai import OpenAI

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "src/config.yaml").read_text(encoding="utf-8"))
    output = root / config["output_dir"]
    chunks = [json.loads(line) for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with OpenAI(timeout=45) as client:
        count = refresh_index(client, config["embedding_model"], chunks, output / "dense_index.json")
    print(f"Indexed {len(chunks)} chunks. Computed {count} new embeddings.")


if __name__ == "__main__":
    main()

"""Score retrieval independently and optionally export answers for human review."""

import argparse
import json
from math import log2
from pathlib import Path
from statistics import mean

import yaml

from .main import ask
from .retrieval import ChunkIndex, retrieval_options


def retrieval_metrics(retrieved, relevant, k):
    hits = [int(chunk_id in relevant) for chunk_id in retrieved[:k]]
    dcg = sum(hit / log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / log2(i + 2) for i in range(min(k, len(relevant))))
    return {"Recall": sum(hits) / len(relevant), "Precision": sum(hits) / k,
            "MRR": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0), "nDCG": dcg / ideal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--generate", action="store_true", help="Request live answers for manual review.")
    parser.add_argument("--no-retry", action="store_true", help="Disable second search for a live baseline.")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be at least 1")
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "src/config.yaml").read_text(encoding="utf-8"))
    cases = yaml.safe_load((root / "data/evaluation.yaml").read_text(encoding="utf-8"))
    output = root / config["output_dir"]
    chunks = [json.loads(line) for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    index = ChunkIndex(chunks)
    known = {chunk["id"] for chunk in chunks}
    stale = {key for case in cases for key in case["relevant"]} - known
    if stale:
        raise ValueError(f"Refresh evaluation labels after changing chunk boundaries: {sorted(stale)}")

    def run(client=None):
        options = retrieval_options(config, output, chunks) if client else {}
        modes = [{"mode": "tfidf"}, {"mode": "bm25"}]
        if options.get("mode") == "hybrid":
            modes.append(options)
        for mode in modes:
            scores = []
            for case in cases:
                if case["relevant"]:
                    hits = index.retrieve(case["question"], case.get("previous_question", ""), args.k,
                                          intent=case.get("intent", "search"), client=client, **mode)
                    scores.append(retrieval_metrics([c["id"] for c in hits], set(case["relevant"]), args.k))
            metrics = "  ".join(f"{key}@{args.k}={mean(row[key] for row in scores):.3f}" for key in scores[0])
            print(f"{mode['mode']}: {metrics} ({len(scores)} supported questions; labeled routing)")
        if client:
            records = []
            for case in cases:
                history = [case["previous_question"]] if case.get("previous_question") else []
                response = ask(client, config["chat_model"], index, case["question"], history,
                               config["retrieval_top_k"], retrieval=options,
                               context_max_words=config["context_max_words"], verify_claims=config["verify_claims"],
                               retry_search=not args.no_retry)
                records.append({**case, "answer": response, "faithfulness": None,
                                "answer_relevance": None, "correctness": None})
            path = output / ("generation_review_no_retry.jsonl" if args.no_retry else "generation_review.jsonl")
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n", encoding="utf-8")
            print(f"Saved {len(records)} answers for manual review to {path}")

    if args.generate:
        from openai import OpenAI
        with OpenAI(timeout=45) as client:
            run(client)
    else:
        run()


if __name__ == "__main__":
    main()

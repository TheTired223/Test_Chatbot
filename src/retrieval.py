"""Rank local PDF chunks for an open-ended user query."""

import re
from collections import Counter
from pathlib import PurePosixPath

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .dense_index import embed, load_vectors


def retrieval_options(config, output, chunks):
    mode = config.get("retrieval_mode", "tfidf")
    if mode != "hybrid":
        return {"mode": mode}
    model = config["embedding_model"]
    return {"mode": mode, "model": model, "dense_min_cosine": config["dense_min_cosine"],
            "dense_vectors": load_vectors(output / "dense_index.json", model, chunks)}


class ChunkIndex:
    def __init__(self, chunks):
        if not chunks:
            raise ValueError("The chunk index is empty.")
        self.chunks = chunks
        self.titles = {PurePosixPath(chunk["source"]).stem for chunk in chunks}
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        documents = [f"{PurePosixPath(c['source']).stem} {c['section']} {c['text']}" for c in chunks]
        self.vectors = self.vectorizer.fit_transform(documents)
        self.tokenize = self.vectorizer.build_analyzer()
        self.term_counts = [Counter(self.tokenize(text)) for text in documents]
        frequencies = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {term: np.log1p((len(chunks) - count + 0.5) / (count + 0.5)) for term, count in frequencies.items()}
        lengths = np.array([sum(counts.values()) for counts in self.term_counts])
        self.length_penalty = 1.5 * (0.25 + 0.75 * lengths / lengths.mean())

    def mentioned_titles(self, text):
        return {title for title in self.titles if re.search(rf"\b{re.escape(title)}\b", text, re.I)}

    def _bm25(self, query):
        scores = np.zeros(len(self.chunks))
        for term in set(self.tokenize(query)) & self.idf.keys():
            counts = np.array([document[term] for document in self.term_counts])
            scores += self.idf[term] * 2.5 * counts / (counts + self.length_penalty)
        return scores

    def _overview_chunks(self, eligible, top_k):
        by_source = {}
        for i in eligible:
            chunk = self.chunks[i]
            if chunk["section"].casefold() in {"overview", "plot"}:
                by_source.setdefault(chunk["source"], []).append(chunk)
        for chunks in by_source.values():
            chunks.sort(key=lambda chunk: (chunk["section"].casefold() != "overview", chunk["pages"][0]))
        # Round-robin gives each film an opening passage before adding detail.
        ordered = [chunks[i] for i in range(2) for chunks in by_source.values() if i < len(chunks)]
        return ordered[:top_k]

    def retrieve(self, question, previous_question="", top_k=8, *, mode="tfidf", client=None,
                 model=None, dense_vectors=None, dense_min_cosine=0.30, intent="search", source_files=None):
        if mode not in {"tfidf", "bm25", "hybrid"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        titles = self.mentioned_titles(question) if source_files is None else {
            PurePosixPath(source).stem for source in source_files
        }
        query = question
        if source_files is None and not titles and previous_question:
            titles = self.mentioned_titles(previous_question)
            if titles:
                query = f"{' '.join(sorted(titles))}: {question}"
        eligible = [i for i, chunk in enumerate(self.chunks)
                    if not titles or PurePosixPath(chunk["source"]).stem in titles]
        if intent == "overview":
            overview = self._overview_chunks(eligible, top_k)
            if overview:
                return overview

        def rank(scores, threshold):
            return sorted((i for i in eligible if scores[i] > threshold), key=lambda i: (-scores[i], i))

        if mode == "tfidf":
            ranked = rank((self.vectors @ self.vectorizer.transform([query]).T).toarray().ravel(), 0)
        else:
            ranked = rank(self._bm25(query), 0)
        if mode == "hybrid":
            if client is None or dense_vectors is None or not model:
                raise ValueError("Hybrid retrieval requires an OpenAI client and a built dense index.")
            vector = np.asarray(embed(client, model, [query])[0], dtype=float)
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("The query embedding is invalid.")
            dense = rank(dense_vectors @ (vector / norm), dense_min_cosine)
            fusion = Counter()
            for ranking in (ranked, dense):
                for position, i in enumerate(ranking, 1):
                    fusion[i] += 1 / (60 + position)
            ranked = sorted(fusion, key=lambda i: (-fusion[i], i))

        if len(titles) > 1:
            first_per_source = {}
            for i in ranked:
                first_per_source.setdefault(self.chunks[i]["source"], i)
            first = list(first_per_source.values())
            ranked = first + [i for i in ranked if i not in first]
        seen, selected = set(), []
        for i in ranked:
            chunk = self.chunks[i]
            key = (chunk["source"], " ".join(chunk["text"].split()))
            if key not in seen:
                seen.add(key)
                selected.append(chunk)
        return selected[:top_k]

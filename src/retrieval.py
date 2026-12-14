"""Rank local PDF chunks for an open-ended user query."""

import re
from pathlib import PurePosixPath

from sklearn.feature_extraction.text import TfidfVectorizer


class ChunkIndex:
    def __init__(self, chunks):
        self.chunks = chunks
        self.titles = {PurePosixPath(chunk["source"]).stem for chunk in chunks}
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.vectors = self.vectorizer.fit_transform(
            [f"{PurePosixPath(c['source']).stem} {c['section']} {c['text']}" for c in chunks]
        )

    def _mentioned_titles(self, text):
        return {title for title in self.titles if re.search(rf"\b{re.escape(title)}\b", text, re.I)}

    def retrieve(self, question, previous_question="", top_k=8):
        question_vector = self.vectorizer.transform([question])
        scores = (self.vectors @ question_vector.T).toarray().ravel()
        titles = self._mentioned_titles(question)
        if not titles and previous_question:
            titles = self._mentioned_titles(previous_question)
            previous_vector = self.vectorizer.transform([previous_question])
            scores += 0.25 * (self.vectors @ previous_vector.T).toarray().ravel()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if titles:
            matches = [i for i in ranked if PurePosixPath(self.chunks[i]["source"]).stem in titles and scores[i] > 0]
            # Ensure a question naming both films receives evidence from both.
            first_per_title = {}
            for i in matches:
                first_per_title.setdefault(self.chunks[i]["source"], i)
            first = list(first_per_title.values())
            ranked = first + [i for i in matches if i not in first]
        return [self.chunks[i] for i in ranked[:top_k] if scores[i] > 0]

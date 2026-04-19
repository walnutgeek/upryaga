# src/upryaga/memory.py
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import (
    TfidfVectorizer,  # pyright: ignore[reportMissingModuleSource]
)
from sklearn.metrics.pairwise import (
    cosine_similarity,  # pyright: ignore[reportMissingModuleSource,reportUnknownVariableType]
)

from upryaga.types import Experience, Problem


class ReflexionMemory:
    """
    File-based episodic memory using TF-IDF similarity for retrieval.
    Prioritizes failure experiences with reflections over successes.
    """

    path: Path
    _experiences: list[Experience]

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._experiences = []
        self._load()

    def _storage_file(self) -> Path:
        return self.path / "experiences.jsonl"

    def _load(self) -> None:
        storage = self._storage_file()
        if not storage.exists():
            return
        for line in storage.read_text().splitlines():
            if line.strip():
                self._experiences.append(Experience.model_validate_json(line))

    async def store(self, experience: Experience) -> None:
        self._experiences.append(experience)
        with open(self._storage_file(), "a") as f:
            f.write(experience.model_dump_json() + "\n")

    async def retrieve(self, problem: Problem, k: int = 3) -> list[Experience]:
        if not self._experiences:
            return []

        corpus = [exp.problem.question for exp in self._experiences]
        corpus.append(problem.question)

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]

        query_vec = tfidf_matrix[-1]  # pyright: ignore[reportUnknownVariableType]
        doc_vecs = tfidf_matrix[:-1]  # pyright: ignore[reportUnknownVariableType]

        similarities: np.ndarray[tuple[int], np.dtype[np.float64]] = cosine_similarity(  # pyright: ignore[reportUnknownVariableType,reportUnknownMemberType]
            query_vec,
            doc_vecs,  # pyright: ignore[reportUnknownArgumentType]
        ).flatten()

        # Build scored list: boost failures with reflections
        scored: list[tuple[float, int]] = []
        for idx, sim in enumerate(similarities):  # pyright: ignore[reportUnknownArgumentType]
            exp = self._experiences[idx]
            boost = 1.5 if (not exp.correct and exp.reflection) else 1.0
            scored.append((float(sim) * boost, idx))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[Experience] = []
        for _, idx in scored[:k]:
            results.append(self._experiences[idx])

        return results

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from rag.embedding import Embedder
from nltk.tokenize import PunktSentenceTokenizer

_tokenizer = PunktSentenceTokenizer()

_SENTENCE = re.compile(
    r"[^。！？!?;；]+?(?:[。！？!?;；]+|\.+(?=\s|$)|$)", re.MULTILINE
)
_CONNECTOR = re.compile(r"\-\n")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int


def split_sentences(text: str) -> list[Sentence]:
    #  with open("split_sentences_debug.txt", "w", encoding="utf-8") as debug_file:
    #     print("Text for splitting:", repr(text), file=debug_file)
    #     print("Connecting ...", file=debug_file)
    text = _CONNECTOR.sub("", text)
    # print("Connected text:", repr(text), file=debug_file)
    # print("Spliting ...", file=debug_file)
    text = re.sub(r"\n", " ", text)
    return [
        Sentence(text[s:e].strip(), s, e)
        for s, e in _tokenizer.span_tokenize(text)
        if text[s:e].strip()
    ]


class SemanticChunker:
    def __init__(self, embedder: Embedder, threshold: float):
        self.embedder = embedder
        self.threshold = threshold

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text)
        if not sentences:
            return []
        vectors = self.embedder.embed([s.text for s in sentences])
        chunks = [[0]]
        for i in range(1, len(sentences)):
            if cosine(vectors[i - 1], vectors[i]) < self.threshold:
                chunks.append([i])
            else:
                chunks[-1].append(i)
        # Join sentence texts directly: split_sentences rewrites the text, so the original offsets are no longer reliable
        return [_join(sentences[i] for i in g) for g in chunks]


_CJK_END = "。！？；"


def _join(sentences) -> str:
    text = ""
    for s in sentences:
        if text and text[-1] not in _CJK_END:
            text += " "
        text += s.text
    return text


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

if __name__ == "__main__":
    text = "xxxxx. faoijfoa. aaaae.g.bbbb."
    print(split_sentences(text))
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from rag.embedding import Embedder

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
     with open("split_sentences_debug.txt", "w", encoding="utf-8") as debug_file:
        print("Text for splitting:", repr(text), file=debug_file)
        print("Connecting ...", file=debug_file)
        text = _CONNECTOR.sub("", text)
        print("Connected text:", repr(text), file=debug_file)
        print("Spliting ...", file=debug_file)
        text = re.sub(r"\n", " ", text)
        sentences = []
        for match in _SENTENCE.finditer(text):
            raw = match.group()
            start = match.start() + (len(raw) - len(raw.lstrip()))
            end = match.end() - (len(raw) - len(raw.rstrip()))
            if start < end:
                sentences.append(Sentence(text[start:end], start, end))
        print("Split sentences:",repr(sentences), file=debug_file)
        return sentences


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
        # 直接拼接句子文本：split_sentences 内部会改写文本，原文偏移量不再可靠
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
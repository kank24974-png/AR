"""Rerank module: rerank retrieval results with BAAI/bge-reranker-v2-m3 and evaluate on microsoft/ms_marco.

Evaluation: python -m rag.rerank.rerank
"""

from __future__ import annotations

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from utils import RERANKER_DATASET,download_model, RERANKER_QWEN, REPO_QWEN, BATCH_SIZE, MAX_LENGTH
from sentence_transformers import CrossEncoder

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DATASET_NAME = "microsoft/ms_marco"
DATASET_CONFIG = "v2.1"
EVAL_SAMPLES = 1000

is_eval=False

def rerank(retrieved, query):
    """Return the retrieval results sorted by rerank score descending. Elements may be RetrievalResult or plain text."""
    items = list(retrieved)
    if not items:
        return []
    texts = [getattr(r, "text", r) for r in items]
    scores = get_model().score(query, texts)
    order = sorted(range(len(items)), key=scores.__getitem__, reverse=True)
    return [items[i] for i in order]


def eval(model_name, model_path):
    global is_eval
    is_eval=True

    print("Getting model")
    model = get_model(model_name,model_path)
    print("Getting data")
    data = get_data()
    print("Extracting data in the given format")
    input, r_output = extract(data)
    print("Input and r_output:")
    print(input[:10])
    print(r_output[:10])
    print("Transforming r_output")
    r_output = transform(r_output)
    print("The first 5 samples in r_output")
    print(r_output[:5])

    print("Model generating")
    output = model(input)
    print("The first 5 output from the model")
    acc = accuracy(r_output, output)
    print(f"The accuracy of the model on the 1000 samples:{acc}")

    print(acc * 100, "%")


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME, model_path=None):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if not os.path.exists(model_path):
            download_model(model_name,model_path)
        self.model_prefix=model_path.split("/")[1].split('-')[0]
        if self.model_prefix=='bge':
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True).to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.model_prefix=='Qwen3':
            self.model = CrossEncoder(model_path)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self.model_prefix=='bge':
            return self._score_pairs([[query, p] for p in passages])
        if self.model_prefix=='Qwen3':
            return self.model.predict([query,passage] for passage in passages)

    def __call__(self, samples: list[dict]) -> list[int]:
        """Each sample is {query, passages}; returns the index of the passage with the highest rerank score."""
        pairs, lengths = [], []
        for sample in samples:
            lengths.append(len(sample["passages"]))
            pairs.extend([sample["query"], p] for p in sample["passages"])
        if self.model_prefix=='bge':
            scores = self._score_pairs(pairs)
        if self.model_prefix=='Qwen3':
            scores = self.model.predict(pairs)

        predictions, offset = [], 0
        for n in lengths:
            window = scores[offset : offset + n]
            offset += n
            predictions.append(max(range(n), key=window.__getitem__))
        return predictions

    def _score_pairs(self, pairs: list[list[str]]) -> list[float]:
        scores: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), BATCH_SIZE):
                batch = self.tokenizer(
                    pairs[i : i + BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(self.device)
                score=self.model(**batch).logits.view(-1).float().cpu().tolist()
                print(f"The {i}th batch scores: ")
                print(score)
                scores.extend(score)
        return scores


_MODEL: Reranker | None = None


def get_model(model_name, model_path) -> Reranker:
    global _MODEL
    if _MODEL is None:
        _MODEL = Reranker(model_name=model_name, model_path=model_path)
    return _MODEL


def get_data():
    from datasets import load_from_disk
    from utils import download_dataset
    if not os.path.exists(RERANKER_DATASET):
        download_dataset(DATASET_NAME, subset=DATASET_CONFIG)
    dataset = load_from_disk(RERANKER_DATASET)
    if is_eval:
        dataset = dataset.select(EVAL_SAMPLES)
    return dataset
    
def extract(data):
    # input: the return value of get_data()
    # output: (list[dict{query,[passages]}], list[list])
    # For the first output, each element of the outer list is one sample; in the inner dict the first element is
    # the query (str) and the second is the list of all candidate texts, without the is_selected values.
    # For the second output, each element is an is_selected list.
    inputs, labels = [], []
    for sample in data:
        passages = sample["passages"]
        texts, selected = list(passages["passage_text"]), list(passages["is_selected"])
        if not texts or 1 not in selected:
            continue
        inputs.append({"query": sample["query"], "passages": texts})
        labels.append(selected)
        if len(inputs) >= EVAL_SAMPLES:
            break
    return inputs, labels


def transform(l):
    ans = []
    for i, lst in enumerate(l):
        for j, n in enumerate(lst):
            if n == 1:
                ans.append(j)
                break
            if j == len(lst) - 1 and n != 1:
                raise Exception("There is not 1 in is_selected")
    return ans


def accuracy(r_out, out):
    count = 0
    for i, j in zip(r_out, out):
        if i == j:
            count += 1
    return count / len(out)


if __name__ == "__main__":
    eval(REPO_QWEN, RERANKER_QWEN)

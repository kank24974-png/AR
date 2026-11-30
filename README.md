# Augmented Retrieval (AR ~~RAG~~)

A locally run multimodal document retrieval framework: parse documents (PDF / Markdown / TXT / JSON / HTML), semantically chunk them and vectorize the chunks together with their images into SQLite and Qdrant, then refine the initial cosine-similarity retrieval with a reranker for more precise results.

## Install
```bash
git clone https://github.com/kank24974-png/AR
cd AR
python -m venv myenv && cd myenv\Scripts\activate.bat
pip install -r requirements.txt
```
## Take a glance

```bash
myenv/Scripts/python tests/test_pipeline.py     # ingest dataset/cs.AI/2509.23796v1.pdf (downloaded from arXiv if missing) and run one query
```

## Getting start

### As a library

```python
from rag import RAGPipeline, Settings

p = RAGPipeline(Settings())                 # default data directory ./data; pass Settings(data_dir=...) to change it

# 1. Add: files or directories (recursive). Parse -> chunk -> extract images -> embed -> write to SQLite and Qdrant
p.add_files(["dataset/cs.AI/2509.23796v1.pdf", "docs/"])

# 2. Retrieve: top_k is the number of results kept by stage 1 (text + images), top_n the number of text results kept after reranking
results = p.query(["What is the event horizon of a black hole?", "How do agents generate a level?"], top_k=10, top_n=3)
for hits in results:                       # one list per question, same order as the input
    for h in hits:
        if h.kind == "image":
            h.caption, h.image             # caption, PNG bytes
        else:
            h.text, h.rerank_score          # text, rerank score

# 3. Delete: remove documents / chunks / images from SQLite and all corresponding vectors from Qdrant
p.delete_files(["dataset/cs.AI/2509.23796v1.pdf"])
p.list_documents()                          # documents in the database (ID, source, chunks, images)
p.delete_document(doc_id)                   # or delete by document ID
p.close()
```

### Command line

```bash
myenv/Scripts/python -m rag ingest dataset/cs.AI/xxx.pdf    # directories work too
myenv/Scripts/python -m rag list                              # list documents
myenv/Scripts/python -m rag query "question" --top-k 10 --top-n 3  # writes output.txt, log/retrieval.txt (before rerank), log/rerank.txt (after rerank); images go to log/images/
myenv/Scripts/python -m rag delete dataset/cs.AI/xxx.pdf      # or --doc-id 3 5
```

The global option `--data-dir PATH` selects the data directory (holds `rag.db` and `qdrant/`).

## Configuration (`Settings` in `rag/config.py`)

| Field | Default | Description |
|---|---|---|
| `embedding_model` | `Qwen/Qwen3-VL-Embedding-2B` | Embedding model; the collection name changes with it, so existing data must be re-ingested |
| `data_dir` | `./data` | Storage directory for SQLite and Qdrant |
| `chunk_threshold` | `0.4` | Split when adjacent sentences are less similar than this |
| `top_k` / `top_n` | `5` / `5` | Results kept by stage 1 / text results kept after reranking |
| `retrieval_threshold` | `0.4` | Cosine similarity threshold (calibrated on the old model; around 0.5 is recommended for Qwen3-VL) |
| `rerank_model` / `rerank_model_path` | bge-reranker-v2-m3 | Rerank model repository and local path |

The environment variables `RAG_EMBEDDING_MODEL`, `RAG_EMBEDDING_DEVICE` and `RAG_DATA_DIR` override the corresponding fields.

## Default model

| Purpose | Model | Notes |
|---|---|---|
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` | 2048 dimensions; text and images share one vector space |
| Rerank | `BAAI/bge-reranker-v2-m3` | Local path `model/bge-reranker-v2-m3`, downloaded automatically when missing |

## Output format

| File | Content |
|---|---|
| `log/chunks.txt` | Semantic chunking result: every chunk of the document (test script only) |
| `log/retrieval.txt` | Results before reranking (stage-1 vector search, text + images) |
| `log/rerank.txt` | Final results after reranking |
| `log/images/` | Retrieved images (PNG) |
| `output.txt` | The question and the retrieved content (similarity + rerank score + full text) |

Every run of `rag query` or `tests/test_pipeline.py` overwrites the files above.

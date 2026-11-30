# Augmented Retrieval（AR ~~RAG~~）

一个本地运行的多模态文档检索框架：解析文档（ PDF / Markdown / TXT / JSON / HTML ）、语义分块并连同图片一起向量化存入 SQLite 与 Qdrant，余弦相似初步检索后进一步重排，实现更精确的检索

## Install
```bash
git clone https://github.com/kank24974-png/AR
cd AR
python -m venv myenv && cd myenv\Scripts\activate.bat
pip install -r requirements.txt
```
## Take a glance

```bash
myenv/Scripts/python tests/test_pipeline.py     # 下载10个pdf并使用本地问题例子进行测试
```

## Getting start

### 作为库调用

```python
from rag import RAGPipeline, Settings

p = RAGPipeline(Settings())                 # 默认数据目录 ./data，可传 Settings(data_dir=...)

# 1. 添加：文件或文件夹（递归）。解析 → 分块 → 提取图片 → 嵌入 → 写入 SQLite 和 Qdrant
p.add_files(["dataset/cs.AI/2509.23796v1.pdf", "docs/"])

# 2. 检索：top_k 为第一阶段保留条数（文本 + 图片），top_n 为重排后保留的文本条数
results = p.query(["黑洞的事件视界是什么？", "How do agents generate a level?"], top_k=10, top_n=3)
for hits in results:                       # 与问题顺序一一对应
    for h in hits:
        if h.kind == "image":
            h.caption, h.image             # 图注、PNG 字节
        else:
            h.text, h.rerank_score          # 文本、重排分数

# 3. 删除：删 SQLite 中的文档 / 分块 / 图片，以及 Qdrant 中全部对应向量
p.delete_files(["dataset/cs.AI/2509.23796v1.pdf"])
p.list_documents()                          # 查看库中文档（ID、来源、分块数、图片数）
p.delete_document(doc_id)                   # 也可按文档 ID 删
p.close()
```

### 命令行

```bash
myenv/Scripts/python -m rag ingest dataset/cs.AI/xxx.pdf    # 也可以传文件夹
myenv/Scripts/python -m rag list                              # 列出文档
myenv/Scripts/python -m rag query "问题" --top-k 10 --top-n 3 # 图片保存到 数据目录/images/
myenv/Scripts/python -m rag delete dataset/cs.AI/xxx.pdf      # 或 --doc-id 3 5
```

全局选项 `--data-dir 路径` 指定数据目录（含 `rag.db` 与 `qdrant/`）。

## 配置（`rag/config.py` 的 `Settings`）

| 字段 | 默认值 | 说明 |
|---|---|---|
| `embedding_model` | `Qwen/Qwen3-VL-Embedding-2B` | 嵌入模型，换模型后集合名随之变化，旧数据需重新入库 |
| `data_dir` | `./data` | SQLite 与 Qdrant 的存储目录 |
| `chunk_threshold` | `0.4` | 相邻句相似度低于此值切分 |
| `top_k` / `top_n` | `5` / `5` | 第一阶段保留条数 / 重排后文本条数 |
| `retrieval_threshold` | `0.4` | 余弦相似度阈值（按旧模型校准，Qwen3-VL 下建议 0.5 左右） |
| `rerank_model` / `rerank_model_path` | bge-reranker-v2-m3 | 重排模型仓库与本地路径 |

环境变量 `RAG_EMBEDDING_MODEL`、`RAG_EMBEDDING_DEVICE`、`RAG_DATA_DIR` 可覆盖对应项。

## Default model

| 用途 | 模型 | 说明 |
|---|---|---|
| 嵌入 | `Qwen/Qwen3-VL-Embedding-2B` | 2048 维，文本与图片共用一个向量空间 |
| 重排 | `BAAI/bge-reranker-v2-m3` | 本地路径 `model/bge-reranker-v2-m3`，不存在时自动下载 |

## Output format

| 文件 | 内容 |
|---|---|
| `log/chunks.txt` | 语义分片结果：每篇文档的全部分块 |
| `log/retrieval.txt` | 检索结果（重排前，第一阶段向量检索，文本 + 图片） |
| `log/rerank.txt` | 重排后的最终结果 |
| `log/images/` | 检索到的图片（PNG） |
| `output.txt` | 每个问题、检索到的内容、正确内容（回答 + 出处 quote），末尾为 quote 命中数 |


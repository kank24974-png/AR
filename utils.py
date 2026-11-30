RERANKER_DATASET_SPLIT="validation"
RERANKER_DATASET="data/ms_marco"
RERANKER_BGE="model/bge-reranker-v2-m3"
REPO_QWEN="Qwen/Qwen3-Reranker-0.6B"
REPO_BGE="BAAI/bge-reranker-v2-m3"
RERANKER_QWEN="model/Qwen3-Reranker-0.6B"
BATCH_SIZE = 64
MAX_LENGTH = 512


# load huggingface dataset for unvoiding repeat downloading 
from datasets import load_dataset, load_from_disk

def download_dataset(path, subset=None, split=RERANKER_DATASET_SPLIT, save_path=RERANKER_DATASET):
    dataset = load_dataset(path, subset, split=split)
    dataset.save_to_disk(save_path)

def download_model(model, save_path):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=model, local_dir=save_path)

def clean():
    dataset=load_from_disk(RERANKER_DATASET)
    dataset = dataset.filter(lambda x: 'No Answer Present.' not in x["answers"])
    import shutil, os

    temp_path = RERANKER_DATASET + "_temp"
    dataset.save_to_disk(temp_path)
    shutil.rmtree(RERANKER_DATASET)   # remove the old directory
    os.rename(temp_path, RERANKER_DATASET)  # rename to the final directory
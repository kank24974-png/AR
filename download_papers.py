# -*- coding: utf-8 -*-
r"""按 primary_category 分文件夹下载 arxiv_ai_ml_papers.csv 中的全部论文 PDF。

用法（在本机终端运行）：
    python -m pip install certifi
    python E:\RAG\download_papers.py                # 默认 4 线程，官方源
    python E:\RAG\download_papers.py --workers 8    # 网络好可加大并发
    python E:\RAG\download_papers.py --mirror       # 走中科院镜像 xxx.itp.ac.cn（国内通常更快）

支持断点续传：中断后重跑同一命令，自动跳过已下载成功的文件。
运行时控制台每秒刷新一行实时进度条（百分比/速度/剩余时间/进行中任务数），
也可随时打开 E:\RAG\download_progress.json 查看；日志看 E:\RAG\download_log.txt，
失败清单 E:\RAG\download_failed.csv（重跑脚本即可只补失败的）。
"""
import argparse
import csv
import json
import os
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import certifi

CSV_PATH = r"E:\RAG\arxiv_ai_ml_papers.csv"
OUT_ROOT = r"E:\RAG\dataset"
LOG_PATH = r"E:\RAG\download_log.txt"
FAIL_PATH = r"E:\RAG\download_failed.csv"
PROGRESS_PATH = r"E:\RAG\download_progress.json"

TIMEOUT = 90
MAX_RETRY = 3
UA = {"User-Agent": "Mozilla/5.0 (research dataset builder)"}
SSL_CTX = ssl.create_default_context(cafile=certifi.where())

_lock = threading.Lock()
_stats = {"done": 0, "skipped": 0, "failed": 0, "processed": 0}
_failed_rows = []
_start = time.time()
_total = 0
_inflight = 0
_stop = threading.Event()
_line_len = 0


def log(msg):
    global _line_len
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg
    with _lock:
        print("\r" + " " * _line_len + "\r", end="", flush=True)  # 先清掉进度行
        _line_len = 0
        print(line, flush=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def monitor():
    """后台线程：每秒在控制台刷新一行实时进度条，并定期写 progress.json。"""
    global _line_len
    last_json = 0.0
    while not _stop.is_set():
        with _lock:
            s = dict(_stats)
            inflight = _inflight
        n = s["processed"]
        elapsed = time.time() - _start
        active = s["done"] + s["failed"]
        rate = active / elapsed if elapsed > 0 else 0
        eta_h = (_total - n) / rate / 3600 if rate > 0 else 0.0
        pct = n / _total * 100 if _total else 0.0
        filled = min(40, int(pct // 2.5))
        bar = "#" * filled + "-" * (40 - filled)
        line = (f"\r[{bar}] {pct:5.1f}% ({n}/{_total}) | "
                f"下载{s['done']} 跳过{s['skipped']} 失败{s['failed']} 进行中{inflight} | "
                f"{rate * 60:.1f}篇/分 | 剩余{eta_h:.1f}h")
        with _lock:
            pad = max(0, _line_len - len(line))
            print(line + " " * pad, end="", flush=True)
            _line_len = len(line)
        if time.time() - last_json >= 5:
            with open(PROGRESS_PATH, "w", encoding="utf-8") as pf:
                json.dump({"processed": n, "total": _total,
                           "downloaded": s["done"], "skipped": s["skipped"],
                           "failed": s["failed"], "inflight": inflight,
                           "papers_per_min": round(rate * 60, 2),
                           "eta_hours": round(eta_h, 2)}, pf, ensure_ascii=False)
            last_json = time.time()
        _stop.wait(1.0)


def is_valid_pdf(path):
    try:
        if os.path.getsize(path) < 10240:  # 小于10KB视为无效
            return False
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=TIMEOUT, context=SSL_CTX) as resp:
        data = resp.read()
    if not data.startswith(b"%PDF-"):
        raise ValueError("返回内容不是PDF（可能是错误页/限流页）")
    return data


def handle(row, use_mirror):
    pid = row["paper_id"].strip()
    cat = row["primary_category"].strip() or "unknown"
    url = row["pdf_url"].strip()
    if use_mirror:
        url = url.replace("https://arxiv.org/", "https://xxx.itp.ac.cn/")
    cat_dir = os.path.join(OUT_ROOT, cat)
    os.makedirs(cat_dir, exist_ok=True)
    dest = os.path.join(cat_dir, pid + ".pdf")

    if is_valid_pdf(dest):
        with _lock:
            _stats["skipped"] += 1
            _stats["processed"] += 1
        return

    global _inflight
    with _lock:
        _inflight += 1
    ok = False
    for attempt in range(1, MAX_RETRY + 1):
        try:
            data = fetch(url)
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            ok = True
            break
        except Exception as e:
            wait = 15 * attempt
            log(f"重试 {attempt}/{MAX_RETRY} {pid}: {repr(e)[:120]}（{wait}s后）")
            time.sleep(wait)
    with _lock:
        _inflight -= 1

    with _lock:
        _stats["processed"] += 1
        if ok:
            _stats["done"] += 1
        else:
            _stats["failed"] += 1
            _failed_rows.append(row)
            log(f"失败 {pid} {url}")


def main():
    global _total
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="并发线程数，建议2~8")
    ap.add_argument("--mirror", action="store_true", help="使用中科院镜像 xxx.itp.ac.cn")
    args = ap.parse_args()

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    _total = len(rows)
    log(f"共 {_total} 篇 | 线程 {args.workers} | 源 {'镜像' if args.mirror else 'arxiv.org'} | 输出 {OUT_ROOT}")

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(handle, row, args.mirror) for row in rows]
            for fu in as_completed(futures):
                fu.result()  # 暴露意外异常
    finally:
        _stop.set()
        mon.join()
        print(flush=True)  # 进度行后换行

    if _failed_rows:
        with open(FAIL_PATH, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(_failed_rows)
    log(f"完成：新下载 {_stats['done']}，已有跳过 {_stats['skipped']}，失败 {_stats['failed']}"
        + (f"，失败清单 {FAIL_PATH}" if _failed_rows else ""))
    with open(PROGRESS_PATH, "w", encoding="utf-8") as pf:
        json.dump({"processed": _total, "total": _total, "downloaded": _stats["done"],
                   "skipped": _stats["skipped"], "failed": _stats["failed"],
                   "finished": True}, pf, ensure_ascii=False)


if __name__ == "__main__":
    main()
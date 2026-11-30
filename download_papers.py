# -*- coding: utf-8 -*-
r"""Download the PDF of every paper in arxiv_ai_ml_papers.csv, grouped into folders by primary_category.

Usage (run in a local terminal):
    python -m pip install certifi
    python E:\RAG\download_papers.py                # default 4 threads, official source
    python E:\RAG\download_papers.py --workers 8    # increase concurrency on a good network
    python E:\RAG\download_papers.py --mirror       # use the CAS mirror xxx.itp.ac.cn (usually faster in mainland China)

Resumable: after an interruption, rerun the same command and files already downloaded are skipped.
While running, the console shows a live progress line refreshed every second (percentage / speed / time left / active tasks);
progress is also written to E:\RAG\download_progress.json, the log goes to E:\RAG\download_log.txt,
and failed papers to E:\RAG\download_failed.csv (rerun the script to retry only the failed ones).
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
        print("\r" + " " * _line_len + "\r", end="", flush=True)  # clear the progress line first
        _line_len = 0
        print(line, flush=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def monitor():
    """Background thread: refresh a live progress line on the console every second and periodically write progress.json."""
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
                f"downloaded {s['done']} skipped {s['skipped']} failed {s['failed']} active {inflight} | "
                f"{rate * 60:.1f} papers/min | {eta_h:.1f}h left")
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
        if os.path.getsize(path) < 10240:  # anything under 10KB is treated as invalid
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
        raise ValueError("Response is not a PDF (probably an error or rate-limit page)")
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
            log(f"Retry {attempt}/{MAX_RETRY} {pid}: {repr(e)[:120]} (in {wait}s)")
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
            log(f"Failed {pid} {url}")


def main():
    global _total
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="number of concurrent threads, 2~8 recommended")
    ap.add_argument("--mirror", action="store_true", help="use the CAS mirror xxx.itp.ac.cn")
    args = ap.parse_args()

    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    _total = len(rows)
    log(f"{_total} papers | threads {args.workers} | source {'mirror' if args.mirror else 'arxiv.org'} | output {OUT_ROOT}")

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(handle, row, args.mirror) for row in rows]
            for fu in as_completed(futures):
                fu.result()  # surface unexpected exceptions
    finally:
        _stop.set()
        mon.join()
        print(flush=True)  # newline after the progress line

    if _failed_rows:
        with open(FAIL_PATH, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(_failed_rows)
    log(f"Done: {_stats['done']} newly downloaded, {_stats['skipped']} already present, {_stats['failed']} failed"
        + (f", failed list in {FAIL_PATH}" if _failed_rows else ""))
    with open(PROGRESS_PATH, "w", encoding="utf-8") as pf:
        json.dump({"processed": _total, "total": _total, "downloaded": _stats["done"],
                   "skipped": _stats["skipped"], "failed": _stats["failed"],
                   "finished": True}, pf, ensure_ascii=False)


if __name__ == "__main__":
    main()
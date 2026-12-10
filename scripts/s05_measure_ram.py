"""Measure actual cold-start time, warm query latency, and RSS memory of the online query runtime."""
from __future__ import annotations

import time

from rag_lab.api import build_default_runtime, current_rss_mb


def main() -> None:
    print(f"RSS before model load : {current_rss_mb():.1f} MB")
    t0 = time.perf_counter()
    engine, store, _s = build_default_runtime()
    t1 = time.perf_counter()
    print(f"Model + client init   : {(t1 - t0):.2f} s | RSS = {current_rss_mb():.1f} MB")

    q = "Quelle est la pression maximale au refoulement de la pompe PC-200 ?"
    t2 = time.perf_counter()
    hits1 = engine.retrieve(q)
    t3 = time.perf_counter()
    hits2 = engine.retrieve(q)
    t4 = time.perf_counter()

    print(f"Cold query (E5+BM25)  : {(t3 - t2)*1000:.1f} ms ({len(hits1)} hits) | RSS = {current_rss_mb():.1f} MB")
    print(f"Warm query (E5+BM25)  : {(t4 - t3)*1000:.1f} ms ({len(hits2)} hits) | RSS = {current_rss_mb():.1f} MB")
    print(f"Collection points     : {store.count()}")


if __name__ == "__main__":
    main()

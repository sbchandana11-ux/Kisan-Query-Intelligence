"""End-to-end build: validate -> process -> train -> index -> topics -> evaluate.

Usage:
    python scripts/build_all.py                 # full build (skips embeddings if absent)
    python scripts/build_all.py --with-embeddings
    python scripts/build_all.py --force         # rebuild processed cache + indexes
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-embeddings", action="store_true",
                    help="also encode queries with the multilingual model")
    ap.add_argument("--force", action="store_true", help="rebuild caches/indexes")
    ap.add_argument("--topics", type=int, default=12)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    from src.data.loader import ensure_processed, ensure_query_index
    from src.data.validate import main as validate_main

    t_all = time.time()

    print("=" * 70)
    print("1/7  dataset validation")
    print("=" * 70)
    validate_main()

    print("\n" + "=" * 70)
    print("2/7  preprocessing -> data/processed")
    print("=" * 70)
    train = ensure_processed("train", force=args.force)
    test = ensure_processed("test", force=args.force)
    print(f"[data] train={train.shape} test={test.shape}")
    print(f"[data] template rows={int(train['is_template'].sum()):,} "
          f"corrupt={int(train['query_corrupt'].sum()):,} "
          f"missing_answer={int(train['answer_missing'].sum()):,}")

    print("\n" + "=" * 70)
    print("3/7  deduplicated query index")
    print("=" * 70)
    index = ensure_query_index(train, force=args.force)
    print(f"[index] {len(index):,} distinct normalised queries")

    print("\n" + "=" * 70)
    print("4/7  QueryType classifier")
    print("=" * 70)
    from src.classification import model as clf
    if args.force or not clf.MODEL_PATH.exists():
        meta = clf.train(train)
    else:
        import json
        meta = json.loads(clf.META_PATH.read_text(encoding="utf-8"))
        print(f"[clf] existing model reused (best={meta['best_model']})")
    print(f"[clf] classes={len(meta['classes'])} features={meta['n_features']:,}")

    print("\n" + "=" * 70)
    print("5/7  TF-IDF retrieval index")
    print("=" * 70)
    from src.retrieval import tfidf_index
    if args.force or not tfidf_index.INDEX_PATH.exists():
        tfidf_index.build(index)
    else:
        print("[tfidf] existing index reused")

    print("\n" + "=" * 70)
    print("6/7  LDA topics")
    print("=" * 70)
    from src.topics import lda_model
    if args.force or not lda_model.LDA_PATH.exists():
        lda_model.build(train, n_topics=args.topics)
    else:
        print("[lda] existing model reused")

    if args.with_embeddings:
        print("\n" + "=" * 70)
        print("6b/7  multilingual embeddings")
        print("=" * 70)
        from src.retrieval import semantic_index
        if args.force or not semantic_index.EMB_PATH.exists():
            try:
                semantic_index.build(index)
            except Exception as exc:
                print(f"[semantic] SKIPPED: {type(exc).__name__}: {exc}")
        else:
            print("[semantic] existing embeddings reused")

    if not args.skip_eval:
        print("\n" + "=" * 70)
        print("7/7  evaluation")
        print("=" * 70)
        from src.evaluation.run_eval import main as eval_main
        eval_main()

    print("\n" + "=" * 70)
    print(f"BUILD COMPLETE in {time.time()-t_all:.1f}s")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

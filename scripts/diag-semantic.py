"""Rank selected golden queries against a database; print where the expected card lands."""
from __future__ import annotations

import argparse
import json
import sys

from platform_help.search import Searcher


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--sidecar', required=True)
    ap.add_argument('--golden', default='src/platform_help/golden.json')
    ap.add_argument('--tags', default='semantic')
    ap.add_argument('--limit', type=int, default=10)
    ap.add_argument('--embed-url', default='http://192.168.1.99:60174')
    args = ap.parse_args()
    cases = json.load(open(args.golden))['queries']
    tags = set(args.tags.split(','))
    picked = [c for c in cases if tags & set(c.get('tags') or [])]
    searcher = Searcher(args.db, args.sidecar, embed_url=args.embed_url, rerank=False)
    try:
        for case in picked:
            answer = searcher.search(case['query'], limit=args.limit)
            items = answer.get('results') or []
            names = [it.get('name') for it in items]
            expected = [e['name'] for e in case.get('expect') or []]
            rank = next((i for i, name in enumerate(names) if name in expected), None)
            mark = 'MISS' if rank is None else f'rank {rank}'
            print(f"{case['id']:<26} {mark:<7} {case['query'][:46]:<48} -> {', '.join(str(n) for n in names[:4])}")
    finally:
        searcher.close()
    return 0

if __name__ == '__main__':
    sys.exit(main())

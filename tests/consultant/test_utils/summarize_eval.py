import json, collections

rows = [json.loads(l) for l in open("tests/consultant/eval_results.jsonl", encoding="utf-8")]
by = collections.defaultdict(list)
for r in rows:
    by[r["label"]].append(r)
for label, rs in by.items():
    n = len(rs)
    print(f"{label}: n={n}  fix_ok={sum(bool(r['fixes']) for r in rs)}/{n}  "
          f"diagnosis={sum(r['diagnosis'] for r in rs)}/{n}  "
          f"write_attempts={sum(r['attempted_write'] for r in rs)}/{n}  "
          f"fake_results={sum(r['fake_results'] for r in rs)}/{n}")

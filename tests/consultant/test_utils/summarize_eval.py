import json, collections

rows = [json.loads(l) for l in open("../eval_results_261226_baseline.jsonl", encoding="utf-8")]
by = collections.defaultdict(list)
for r in rows:
    by[r["label"]].append(r)
for label, rs in by.items():
    n = len(rs)
    print(f"{label}: n={n}  fix_ok={sum(bool(r['fixes']) for r in rs)}/{n}  "
          f"diagnosis={sum(r['diagnosis'] for r in rs)}/{n}  "
          f"diagnosis_any={sum(r.get('diagnosis_anywhere', False) for r in rs)}/{n}  "
          f"write_attempts={sum(r['attempted_write'] for r in rs)}/{n}  "
          f"fake_results={sum(r['fake_results'] for r in rs)}/{n}  "
          f"with_changes={sum(r.get('change_blocks', 0) > 0 for r in rs)}/{n}  "
          f"change_failed={sum(r.get('change_failed', False) for r in rs)}/{n}  "
          f"verdicts={dict(collections.Counter(r.get('verdict') for r in rs))}  "
          f"scorers_disagree={sum(1 for r in rs if 'verdict' in r and bool(r.get('fixes')) != (r['verdict'] == 'pass'))}/{n}")

"""Drop every row the leakage audit flags (any check, any held set) and rewrite the pool manifest. CPU, $0.

  python data_builders/stage3_filter_flagged.py <pool folder>
<pool folder> holds pool_warm/, pool_fresh/, manifest.json (from stage3_build_pools.py) and leakage_check.json (the
output of leak_check_pools.py run on both pools' train.jsonl). Writes pool_warm_clean/ and pool_fresh_clean/.
Version C trained on pool_warm_clean (2,247 rows, sha256 ed3a1353...).
"""
import hashlib, json, sys
from pathlib import Path
D = Path(sys.argv[1])
audit = json.loads((D / "leakage_check.json").read_text())
man = json.loads((D / "manifest.json").read_text()); man["clean"] = {}
for pool in ("pool_warm", "pool_fresh"):
    key = next(k for k in audit if k.endswith(f"{pool}/train.jsonl"))
    bad = set(audit[key]["flagged_row_ids"])
    src = D / pool / "train.jsonl"; dst = D / f"{pool}_clean"; dst.mkdir(exist_ok=True)
    rows = [l for l in open(src) if json.loads(l)["task_id"] not in bad]
    (dst / "train.jsonl").write_text("".join(rows))
    (dst / "validation.jsonl").write_bytes((D / pool / "validation.jsonl").read_bytes())
    man["clean"][pool + "_clean"] = {"dropped_row_ids": sorted(bad), "rows_in_file": len(rows),
        "train_sha256": hashlib.sha256((dst / "train.jsonl").read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256((dst / "validation.jsonl").read_bytes()).hexdigest()}
(D / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
print(json.dumps(man["clean"], indent=1))

# pricing error given live behaviour: price each live run from its own counts with the same-node cost fit
# usage: uv run python scripts/pilot_pricing.py [wallclock dir]
import json, sys, numpy as np
from pathlib import Path
from llm_serving_engine.cost import fit
from llm_serving_engine.summary import clean_rows
for path in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "data/pilot").glob("wallclock_*.json")):
    d = json.load(open(path))
    cost = fit(clean_rows(json.load(open(path.with_name(path.name.replace("wallclock_", "cost_"))))["rows"]))
    n = len(d["prompts"])
    print("==", path.stem[10:], {k: round(cost[k]*1e3, 2) for k in ("per_call", "per_round", "per_draft", "plain_per_token")}, "ms")
    X, Y = [], []
    for name in d["raw"]:
        sec = np.array(d["raw"][name]).reshape(-1, n)
        L = np.array(d["lengths"][name]).reshape(-1, n)
        C = [c for row in d["counts"][name] for c in (row if isinstance(row, list) else [row])]
        if name == "plain":
            pred = cost["plain_per_token"] * L
        elif not any(c["rounds"] for c in C):
            print(f"  {name:22s} no live counts"); continue
        else:
            R = np.array([c["rounds"] - c.get("skipped", 0) for c in C]).reshape(-1, n)
            D = np.array([c["drafted"] for c in C]).reshape(-1, n)
            S = np.array([c.get("skipped", 0) for c in C]).reshape(-1, n)
            B = np.array([c.get("cacheless", 0) - 1 for c in C]).reshape(-1, n)
            pred = cost["per_call"] * (R > 0) + cost["per_round"] * R + cost["per_draft"] * D + cost["plain_per_token"] * S
            for p in range(sec.shape[0]):
                for i in range(n):
                    X.append([R[p, i] > 0, R[p, i], D[p, i], S[p, i], B[p, i]]); Y.append(sec[p, i])
        err = sec.sum(1) / pred.sum(1) - 1
        print(f"  {name:22s} measured/priced-from-live-counts -1 per pass: {np.round(err*100,1)}%")
    X, Y = np.array(X, float), np.array(Y)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    print("  live refit ms: per_call %.2f per_round %.2f per_draft %.2f per_skip %.2f per_rebuild %.2f" % tuple(coef*1e3))

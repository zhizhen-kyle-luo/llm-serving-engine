"""Cross-setup summary: measured speeds per (gpu, target) and replayed rules priced by each setup's cost model."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .cost import fit
from .gate import THRESHOLDS, oracle, per_prompt, seconds, totals
from .policies import CostAware, HFRefit
from .replay import StaticThreshold


def clean_rows(rows):
    """Rows of the last repeat; older files without a repeat key hold two repeats back to back."""
    if "repeat" in rows[0]:
        return rows
    half = len(rows) // 2
    return [dict(r, repeat=0 if i < half else 1) for i, r in enumerate(rows)]


def measured(rows):
    """Measured tokens per second per setting on the last repeat: plain, fixed k, and hf refit."""
    last = max(r["repeat"] for r in rows)
    agg = defaultdict(lambda: [0, 0.0])
    for r in rows:
        if r["repeat"] == last:
            key = "plain" if r["cap"] == 0 else (f"k={r['cap']}" if r["threshold"] == 0 else "hf refit")
            agg[key][0] += r["tokens"]
            agg[key][1] += r["seconds"]
    return {k: t / s for k, (t, s) in agg.items()}


def replayed(logs, cost, max_new_tokens=256):
    """Replayed tokens per second for the main rules under one setup's cost model."""
    c, p = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
    tokens = sum(len(log["gen"]) for log in logs)
    rate = lambda stats: tokens / seconds(stats, cost).sum()
    fixed = {k: rate(per_prompt(logs, max_new_tokens, lambda: StaticThreshold(0.0), cap=k)) for k in range(1, 9)}
    thresholds = {t: rate(per_prompt(logs, max_new_tokens, lambda: StaticThreshold(t))) for t in THRESHOLDS}
    best_t = max(thresholds, key=lambda t: thresholds[t])
    return {
        "plain": tokens / (cost["plain_per_token"] * tokens),
        "best fixed k": max(fixed.values()),
        "hf refit": rate(per_prompt(logs, max_new_tokens, HFRefit)),
        f"best threshold ({best_t})": thresholds[best_t],
        "cost-aware": rate(per_prompt(logs, max_new_tokens, lambda: CostAware(c))),
        "cost-aware + skip": rate(per_prompt(logs, max_new_tokens, lambda: CostAware(c, plain_ratio=p, explore=0.02), persist=True)),
        "oracle": rate(np.array([totals(oracle(log, max_new_tokens)) for log in logs])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-dir", default="data/cost")
    parser.add_argument("--log-dir", default="data/logs")
    args = parser.parse_args()
    logs_cache = {}
    for path in sorted(Path(args.cost_dir).glob("*.json")):
        d = json.load(open(path))
        rows = clean_rows(d["rows"])
        cost = fit(rows)
        gpu, target = path.stem.split("_", 1)
        m = measured(rows)
        plain = m.pop("plain")
        print(f"\n{gpu:6s} {target:24s} draft/round {cost['cost_ratio']:.2f}  plain/round {cost['plain_per_token']/cost['per_round']:.2f}  "
              f"fit error median {cost['median_rel_error']:.1%} max {cost['max_rel_error']:.1%}")
        print("   measured vs plain: " + " ".join(f"{k} {v / plain - 1:+.0%}" for k, v in m.items()) + f"  (plain {plain:.1f} tok/s)")
        log_dir = Path(args.log_dir) / target
        if log_dir.exists() and len(list(log_dir.glob("*.pt"))) == 48:
            if target not in logs_cache:
                logs_cache[target] = [torch.load(p, weights_only=True) for p in sorted(log_dir.glob("*.pt"))]
            r = replayed(logs_cache[target], cost)
            base = r["hf refit"]
            print("   replayed vs hf refit: " + " ".join(f"{k} {v / base - 1:+.0%}" for k, v in r.items()))


if __name__ == "__main__":
    main()

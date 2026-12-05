"""Per-setup comparison of all rules on one log set, separating the effects of skipping and of carrying state across requests.

Every setup is a (GPU node, target) cost file; setups that share a target share its logs. Rules whose
result depends on request order are averaged over a fixed set of shuffled orders.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .cost import fit
from .gate import THRESHOLDS, oracle, per_prompt, seconds, totals
from .policies import CostAware, HFRefit, UCBLength
from .replay import StaticThreshold
from .summary import clean_rows


def orders(n, count):
    out = []
    for seed in range(count):
        order = list(range(n))
        random.Random(seed).shuffle(order)
        out.append(order)
    return out


def evaluate(logs, cost, n_orders, max_new_tokens=256):
    """Tokens per second of each rule under one cost model; order-dependent rules are averaged over n_orders."""
    c, p = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
    tokens = sum(len(log["gen"]) for log in logs)
    domains = np.array([log["domain"] for log in logs])
    rate = lambda stats: tokens / seconds(stats, cost).sum()
    plain_stats = np.array([[0, 0, len(log["gen"]), len(log["gen"])] for log in logs], dtype=float)
    fixed = {0: plain_stats} | {k: per_prompt(logs, max_new_tokens, lambda: StaticThreshold(0.0), cap=k) for k in range(1, 9)}
    thresholds = {t: per_prompt(logs, max_new_tokens, lambda: StaticThreshold(t)) for t in THRESHOLDS}

    def best_per_domain(table):
        """Hindsight choice made separately in each domain: bounds stationary and domain-contextual choices."""
        stats = np.zeros_like(plain_stats)
        for d in set(domains):
            sel = domains == d
            key = min(table, key=lambda k: seconds(table[k][sel], cost).sum())
            stats[sel] = table[key][sel]
        return stats

    def averaged(make, persist):
        if not persist:
            return rate(per_prompt(logs, max_new_tokens, make))
        return float(np.mean([rate(per_prompt(logs, max_new_tokens, make, persist=True, order=o)) for o in orders(len(logs), n_orders)]))

    best_k = max(fixed, key=lambda k: rate(fixed[k]))
    best_t = max(thresholds, key=lambda t: rate(thresholds[t]))
    out = {
        "plain": rate(plain_stats),
        f"best fixed k 0..8 (k={best_k})": rate(fixed[best_k]),
        "best k per domain": rate(best_per_domain(fixed)),
        f"best threshold (t={best_t})": rate(thresholds[best_t]),
        "best threshold or plain per domain": rate(best_per_domain(thresholds | {"plain": plain_stats})),
        "ucb k 0..8": averaged(lambda: UCBLength(c, plain_ratio=p), True),
        "hf refit, reset": averaged(HFRefit, False),
        "hf refit, persistent": averaged(HFRefit, True),
        "cost-aware, reset": averaged(lambda: CostAware(c, full_info=False), False),
        "cost-aware, persistent": averaged(lambda: CostAware(c, full_info=False), True),
        "cost-aware + skip, reset": averaged(lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02), False),
        "cost-aware + skip, persistent": averaged(lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02), True),
        "oracle": rate(np.array([totals(oracle(log, max_new_tokens)) for log in logs])),
    }
    return out, best_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-dir", default="data/cost")
    parser.add_argument("--log-dir", default="data/logs")
    parser.add_argument("--orders", type=int, default=10)
    parser.add_argument("--out", default="data/analysis_dev.json")
    args = parser.parse_args()
    results, logs_cache = {}, {}
    for path in sorted(Path(args.cost_dir).glob("*.json")):
        target = path.stem.split("_", 1)[1]
        log_dir = Path(args.log_dir) / target
        files = sorted(log_dir.glob("*.pt"))
        if not files:
            continue
        if target not in logs_cache:
            logs_cache[target] = [torch.load(f, weights_only=True) for f in files]
        cost = fit(clean_rows(json.load(open(path))["rows"]))
        r, best_t = evaluate(logs_cache[target], cost, args.orders)
        pays = r[f"best threshold (t={best_t})"] > r["plain"]
        results[path.stem] = dict(rates=r, speculation_pays=bool(pays), cost_ratio=cost["cost_ratio"],
                                  plain_ratio=cost["plain_per_token"] / cost["per_round"])
        base = r["hf refit, reset"]
        print(f"\n{path.stem}  draft/round {cost['cost_ratio']:.2f}  speculation pays: {pays}", flush=True)
        print("   vs hf refit (reset): " + "  ".join(f"{k} {v / base - 1:+.1%}" for k, v in r.items()), flush=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

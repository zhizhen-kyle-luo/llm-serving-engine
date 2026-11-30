"""Gate check: does hf's draft-length rule leave measurable throughput on the table in our setup?

Replays each rule on the acceptance logs and prices the rounds with the fitted wall-clock cost model.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .logs import MAX_DRAFT
from .policies import CostAware, HFRefit, UCBLength
from .replay import StaticThreshold, replay

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]


def totals(rounds):
    """(drafting rounds, drafted tokens, tokens produced, plain steps); a round that drafts nothing is a plain target step."""
    drafting = [(d, a) for d, a in rounds if d > 0]
    return np.array([len(drafting), sum(d for d, _ in drafting), sum(a + 1 for _, a in rounds), len(rounds) - len(drafting)], dtype=float)


def oracle(log, max_new_tokens, cap=MAX_DRAFT):
    """Per-round oracle: knows how many drafts would be accepted and drafts exactly that many (zero allowed)."""
    match, s, rounds = log["match"].tolist(), 0, []
    while s < len(match):
        budget = min(cap, max_new_tokens - s - 1)
        run = 0
        while run < budget and s + run < len(match) and match[s + run]:
            run += 1
        rounds.append((run, run))
        s += run + 1
    return rounds


def per_prompt(logs, max_new_tokens, make_rule, cap=MAX_DRAFT, persist=False, order=None):
    """(rounds, drafted, tokens) per prompt; a persistent rule keeps its state across prompts in `order`."""
    out = np.zeros((len(logs), 4))
    rule = make_rule()
    for i in order if order is not None else range(len(logs)):
        if not persist:
            rule = make_rule()
        out[i] = totals(replay(logs[i], max_new_tokens, rule, cap=cap))
    return out


def seconds(stats, cost):
    # the per-call term covers assisted-generation setup (drafter prefill), so a prompt that never drafts does not pay it
    return (cost["per_call"] * (stats[..., 0] > 0) + cost["per_round"] * stats[..., 0] + cost["per_draft"] * stats[..., 1]
            + cost["plain_per_token"] * stats[..., 3])


def bootstrap(a, b, cost, n=2000, seed=0):
    """95% interval of total-time ratio b / a - 1 (positive means a is faster), resampling prompts."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    r = seconds(b[idx], cost).sum(1) / seconds(a[idx], cost).sum(1) - 1
    return np.percentile(r, [2.5, 97.5])


def evaluate(logs, max_new_tokens, cost, orders=5):
    c = cost["per_draft"] / cost["per_round"]
    tokens = sum(len(log["gen"]) for log in logs)
    plain = cost["plain_per_token"] * tokens
    rows = {}
    for k in range(1, 9):
        rows[f"fixed k={k}"] = per_prompt(logs, max_new_tokens, lambda: StaticThreshold(0.0), cap=k)
    rows["static 0.4 (hf, no sklearn)"] = per_prompt(logs, max_new_tokens, lambda: StaticThreshold(0.4))
    rows["hf refit (hf default with sklearn)"] = per_prompt(logs, max_new_tokens, HFRefit)
    grid = {t: per_prompt(logs, max_new_tokens, lambda: StaticThreshold(t)) for t in THRESHOLDS}
    best_t = min(grid, key=lambda t: seconds(grid[t], cost).sum())
    rows[f"best fixed threshold (hindsight, t={best_t})"] = grid[best_t]
    # cross-fit: choose the threshold on one half of each domain's prompts, evaluate on the other half
    halves = [np.arange(len(logs)) % 2 == h for h in (0, 1)]
    crossfit = np.zeros((len(logs), 4))
    for fit_half, eval_half in [(halves[0], halves[1]), (halves[1], halves[0])]:
        t_fit = min(grid, key=lambda t: seconds(grid[t][fit_half], cost).sum())
        crossfit[eval_half] = grid[t_fit][eval_half]
    rows["best fixed threshold (cross-fit)"] = crossfit
    ucb_runs = []
    for seed in range(orders):
        order = list(range(len(logs)))
        random.Random(seed).shuffle(order)
        ucb_runs.append(per_prompt(logs, max_new_tokens, lambda: UCBLength(c), persist=True, order=order))
    rows["UCB over fixed k (bandit, prior work)"] = np.mean(ucb_runs, 0)
    rows["cost-aware, reset per request"] = per_prompt(logs, max_new_tokens, lambda: CostAware(c))
    p = cost["plain_per_token"] / cost["per_round"]
    rows["cost-aware + may skip, reset per request"] = per_prompt(logs, max_new_tokens, lambda: CostAware(c, plain_ratio=p))
    for name, full in [("cost-aware, full info", True), ("cost-aware, drafted-only labels", False)]:
        runs = []
        for seed in range(orders):
            order = list(range(len(logs)))
            random.Random(seed).shuffle(order)
            runs.append(per_prompt(logs, max_new_tokens, lambda: CostAware(c, full_info=full), persist=True, order=order))
        rows[name] = np.mean(runs, 0)
    rows["per-round oracle"] = np.array([totals(oracle(log, max_new_tokens)) for log in logs])

    hf = rows["hf refit (hf default with sklearn)"]
    print(f"cost model: per round {cost['per_round']*1e3:.1f} ms, per draft token {cost['per_draft']*1e3:.1f} ms "
          f"(ratio {c:.2f}), plain decoding {cost['plain_per_token']*1e3:.1f} ms/token")
    print(f"{'rule':44s} {'rounds':>7s} {'drafted':>8s} {'tok/s':>7s} {'vs plain':>9s} {'vs hf refit [95% CI]':>24s}")
    print(f"{'no speculation':44s} {'':7s} {'':8s} {tokens/plain:7.2f} {0:+8.1%}")
    for name, stats in rows.items():
        t = seconds(stats, cost).sum()
        lo, hi = bootstrap(stats, hf, cost)
        print(f"{name:44s} {stats[:,0].sum():7.0f} {stats[:,1].sum():8.0f} {tokens/t:7.2f} {plain/t-1:+8.1%} "
              f"{seconds(hf, cost).sum()/t-1:+8.1%} [{lo:+.1%}, {hi:+.1%}]")
    return rows


def sweep(logs, max_new_tokens, cost, ratios=(0.05, 0.1, 0.2, 0.4, 0.7)):
    """Descriptive: same rules if a draft token cost `ratio` of a round (round cost fixed at the measured value)."""
    print("\ncost ratio sweep (speed vs hf refit; best threshold and cost-aware re-chosen at each ratio)")
    for ratio in ratios:
        cst = dict(cost, per_draft=ratio * cost["per_round"])
        hf = seconds(per_prompt(logs, max_new_tokens, HFRefit), cst).sum()
        best = min(seconds(per_prompt(logs, max_new_tokens, lambda: StaticThreshold(t)), cst).sum() for t in THRESHOLDS)
        ca = seconds(per_prompt(logs, max_new_tokens, lambda: CostAware(ratio), persist=True), cst).sum()
        orc = seconds(np.array([totals(oracle(log, max_new_tokens)) for log in logs]), cst).sum()
        print(f"ratio {ratio:4.2f}: best fixed threshold {hf/best-1:+6.1%}  cost-aware {hf/ca-1:+6.1%}  oracle {hf/orc-1:+6.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="data/logs/gate")
    parser.add_argument("--cost", default="data/cost.json")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    logs = [torch.load(p, weights_only=True) for p in sorted(Path(args.logs).glob("*.pt"))]
    cost = json.load(open(args.cost))["fit"]
    print(f"{len(logs)} prompts, {sum(len(log['gen']) for log in logs)} tokens, "
          f"drafter accept rate {np.mean([log['match'].float().mean().item() for log in logs]):.2f}, "
          f"target self-consistency {np.mean([log['target_consistent'].float().mean().item() for log in logs]):.4f}")
    evaluate(logs, args.max_new_tokens, cost)
    sweep(logs, args.max_new_tokens, cost)


if __name__ == "__main__":
    main()

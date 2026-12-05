"""Every pre-registered comparison, per setup, with a paired bootstrap over prompts stratified by domain.

Rules whose rounds do not depend on the cost model are replayed once per target. Rules that keep state across
requests run in 20 fixed request orders and their per-prompt counts are averaged over orders; resamples reuse
those counts, so a resample does not rerun a persistent rule's learning. Hindsight choices are re-made inside
every resample. Each resample also refits the cost model on resampled timing prompts, so the bounds carry the
cost model's uncertainty; a rule's behaviour stays the one it had with the costs fitted on all timing prompts.
Speed gain of rule a over comparator b is time(b) / time(a) - 1.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .analysis import orders
from .cost import SETTINGS, fit
from .gate import THRESHOLDS, oracle, per_prompt, totals
from .policies import CostAware, HFRefit, UCBLength
from .replay import StaticThreshold
from .summary import clean_rows

MAX_NEW = 256
N_ORDERS = 20
FIXED_K = [f"k={k}" for k in range(1, 9)]
THRESHOLD_NAMES = [f"t={t}" for t in THRESHOLDS]
COST_KEYS = ["per_call", "per_round", "per_draft", "plain_per_token"]
UCB_BONUSES = [0.0, 0.03, 0.1, 0.3, 1.0]
# (rule, comparators): the comparator is the fastest of the listed rules within each resample
COMPARISONS = [
    ("skip persistent", ["plain", "hf persistent"]),
    ("skip persistent", ["plain"]),
    ("hf reset", ["plain"]),
    ("hf persistent", ["plain"]),
    ("skip persistent", ["hf reset"]),
    ("hf persistent", ["hf reset"]),
    ("cost-aware persistent", ["hf persistent"]),
    ("cost-aware persistent", ["plain", "hf persistent"]),
    ("skip persistent", ["ucb"]),
    ("skip persistent", ["tuned threshold or plain"]),
    ("skip persistent", ["best k per domain"]),
    ("skip persistent", ["best threshold or plain per domain"]),
    ("skip persistent", ["skip reset"]),
    ("skip persistent", ["cost-aware persistent"]),
    ("skip persistent, full labels", ["skip persistent"]),
    ("skip persistent", ["oracle"]),
    ("skip persistent, domain blocks", ["tuned threshold or plain"]),
    ("skip persistent, domain blocks", ["skip persistent"]),
    # wall-clock only: the dev-tuned fixed length, and the measured check of the development group
    ("skip persistent", ["fixed best k"]),
    ("best threshold", ["plain"]),
]
# (label, comparison, group, margin): group True is "speculation pays", False is "plain wins", None is every setup;
# a setup passes when the one-sided 95% lower bound of the gain is above the margin (wall-clock: and each kept pass's point);
# a hypothesis is supported only when every setup in its group passes
HYPOTHESES = [
    ("H1", "skip persistent vs plain or hf persistent", True, 0.0),
    ("H2", "skip persistent vs plain", False, -0.06),
    ("H3", "skip persistent vs hf reset", True, 0.0),
    ("H4", "hf persistent vs hf reset", None, 0.0),
    ("H5", "cost-aware persistent vs hf persistent", None, 0.0),
    ("H6", "skip persistent vs ucb", True, 0.0),
    ("H7", "skip persistent vs tuned threshold or plain", None, -0.03),
    ("H8", "skip persistent vs cost-aware persistent", False, 0.0),
    ("H9", "skip persistent vs cost-aware persistent", True, -0.03),
]


def persistent(logs, make):
    return np.stack([per_prompt(logs, MAX_NEW, make, persist=True, order=o) for o in orders(len(logs), N_ORDERS)])


def cost_free_rules(logs):
    rules = {name: per_prompt(logs, MAX_NEW, lambda: StaticThreshold(0.0), cap=k) for k, name in zip(range(1, 9), FIXED_K)}
    rules |= {name: per_prompt(logs, MAX_NEW, lambda: StaticThreshold(t)) for t, name in zip(THRESHOLDS, THRESHOLD_NAMES)}
    rules["plain"] = np.array([[0, 0, len(log["gen"]), len(log["gen"])] for log in logs], dtype=float)
    rules["hf reset"] = per_prompt(logs, MAX_NEW, HFRefit)
    rules["hf persistent"] = persistent(logs, HFRefit)
    rules["oracle"] = np.array([totals(oracle(log, MAX_NEW)) for log in logs])
    return rules


def cost_aware_rules(logs, c, p):
    return {
        "cost-aware reset": per_prompt(logs, MAX_NEW, lambda: CostAware(c, full_info=False)),
        "cost-aware persistent": persistent(logs, lambda: CostAware(c, full_info=False)),
        "skip reset": per_prompt(logs, MAX_NEW, lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02)),
        "skip persistent": persistent(logs, lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02)),
        "skip persistent, full labels": persistent(logs, lambda: CostAware(c, full_info=True, plain_ratio=p, explore=0.02)),
        # log files are grouped by domain, so file order is a drifting stream: one domain after another
        "skip persistent, domain blocks": per_prompt(logs, MAX_NEW, lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02),
                                                     persist=True, order=range(len(logs))),
    }


def features(stats):
    """Per-prompt regressors in COST_KEYS order, so time is their dot product with the costs (same pricing as gate.seconds)."""
    f = np.stack([stats[..., 0] > 0, stats[..., 0], stats[..., 1], stats[..., 3]], axis=-1).astype(float)
    return f.mean(0) if f.ndim == 3 else f


def cost_resamples(rows, n_boot, seed=1):
    """Cost vectors refitted on resampled timing prompts; row 0 is the fit on all of them."""
    last = max(r["repeat"] for r in rows)
    rows = [r for r in rows if r["repeat"] == last]
    # cost.py times every setting on one prompt before moving to the next
    per = len(SETTINGS) + 1
    assert all(r["cap"] == 0 for r in rows[::per]) and len(rows) % per == 0
    prompts = [rows[i : i + per] for i in range(0, len(rows), per)]
    rng = np.random.default_rng(seed)
    picks = [range(len(prompts))] + list(rng.integers(0, len(prompts), (n_boot, len(prompts))))
    fits = [fit([r for i in pick for r in prompts[i]]) for pick in picks]
    return np.array([[f[k] for k in COST_KEYS] for f in fits])


def stratified_indices(domains, n_boot, seed=0):
    """Row 0 is the original sample; the other rows resample prompts within each domain."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(domains == d) for d in sorted(set(domains))]
    idx = np.concatenate([np.concatenate(groups)[None], np.concatenate([rng.choice(g, (n_boot, len(g))) for g in groups], axis=1)])
    return idx, [np.arange(sum(map(len, groups[:i])), sum(map(len, groups[: i + 1]))) for i in range(len(groups))]


def gains(total):
    """Point estimate (row 0) and bootstrap bounds for every comparison whose rules are in `total`."""
    out = {}
    for rule, comps in COMPARISONS:
        if rule in total and all(c in total for c in comps):
            gain = np.min([total[c] for c in comps], axis=0) / total[rule] - 1
            out[f"{rule} vs {' or '.join(comps)}"] = dict(
                point=float(gain[0]), lower_one_sided=float(np.percentile(gain[1:], 5)),
                upper_one_sided=float(np.percentile(gain[1:], 95)),
                ci95=[float(np.percentile(gain[1:], 2.5)), float(np.percentile(gain[1:], 97.5))])
    return out


def verdicts(setups):
    out = {}
    for label, comparison, group, margin in HYPOTHESES:
        rows = {name: r["comparisons"][comparison] for name, r in setups.items()
                if comparison in r["comparisons"] and (group is None or r["speculation_pays"] == group)}
        # wall-clock also needs each kept pass's point estimate above the margin, since the bound leaves out pass-to-pass noise
        ok = {name: g["lower_one_sided"] > margin and all(x > margin for x in g.get("per_pass", [None, 1.0])[1:]) for name, g in rows.items()}
        # hf refit kept across requests refits on its whole history, so its cpu cost grows with the number of prompts
        no_update = {name: g.get("update_time_removed", g)["lower_one_sided"] > margin for name, g in rows.items()}
        out[label] = dict(comparison=comparison, margin=margin, setups=len(ok), passed=sum(ok.values()),
                          failed=[name for name, v in ok.items() if not v], supported=bool(ok) and all(ok.values()),
                          supported_without_update_time=bool(ok) and all(ok.values()) and all(no_update.values()))
    return out


def setup_result(rules, cost_rows, domains, tuned, n_boot):
    feats = {name: features(stats) for name, stats in rules.items()}
    feats["tuned threshold or plain"] = feats[tuned]
    idx, blocks = stratified_indices(domains, n_boot)
    costs = cost_resamples(cost_rows, n_boot)
    priced = lambda f, cols=slice(None), w=costs: np.einsum("bk,bk->b", f[idx[:, cols]].sum(1), w)
    total = {name: priced(f) for name, f in feats.items()}
    best_per_domain = lambda names: sum(np.min([priced(feats[n], b) for n in names], axis=0) for b in blocks)
    total["best k per domain"] = best_per_domain(["plain"] + FIXED_K)
    total["best threshold or plain per domain"] = best_per_domain(["plain"] + THRESHOLD_NAMES)
    out = gains(total)
    # the fitted per-call cost is noisy and decides how much a mostly-skipping rule loses to plain, so show the loss without it
    no_call = costs * np.array([0, 1, 1, 1])
    out["skip persistent vs plain, per-call cost removed"] = gains(
        {name: priced(feats[name], w=no_call) for name in ("skip persistent", "plain")})["skip persistent vs plain"]
    return out, {name: float(t[0]) for name, t in total.items()}


def run_target(job):
    target, log_dir, cost_paths, tuned_file, n_boot = job
    logs = [torch.load(f, weights_only=True) for f in sorted(Path(log_dir).glob("*.pt"))]
    domains = np.array([log["domain"] for log in logs])
    tokens = sum(len(log["gen"]) for log in logs)
    free = cost_free_rules(logs)
    dev = json.load(open(tuned_file)) if tuned_file else None
    results = {}
    for path in cost_paths:
        rows = clean_rows(json.load(open(path))["rows"])
        cost = fit(rows)
        c, p = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
        rules = free | cost_aware_rules(logs, c, p)
        point = lambda name: features(rules[name]).sum(0) @ np.array([cost[k] for k in COST_KEYS])
        # the tuned threshold and the ucb bonus are chosen per setup on development logs; there the choice is in-sample
        ucb = {b: persistent(logs, lambda: UCBLength(c, plain_ratio=p, bonus=b)) for b in ([dev["ucb_bonus"][path.stem]] if dev else UCB_BONUSES)}
        bonus = min(ucb, key=lambda b: features(ucb[b]).sum(0) @ np.array([cost[k] for k in COST_KEYS]))
        rules["ucb"] = ucb[bonus]
        tuned = dev["tuned"][path.stem] if dev else min(["plain"] + THRESHOLD_NAMES, key=point)
        comparisons, times = setup_result(rules, rows, domains, tuned, n_boot)
        results[path.stem] = dict(target=target, cost_ratio=c, plain_ratio=p, tuned=tuned, ucb_bonus=bonus, comparisons=comparisons,
                                  rates={name: tokens / t for name, t in times.items()},
                                  speculation_pays=bool(min(times[n] for n in THRESHOLD_NAMES) < times["plain"]))
        print(f"{path.stem} done", flush=True)
    return results


def predicted_times(logs, cost, tuned, best_k, best_t, order):
    """Replayed time of the timed rules on the wall-clock prompts, persistent rules in `order`, under one cost model."""
    c, p = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
    w = np.array([cost[k] for k in COST_KEYS])
    kept = lambda make: per_prompt(logs, MAX_NEW, make, persist=True, order=order)
    rules = cost_free_rules(logs) | {
        "hf persistent": kept(HFRefit), "cost-aware persistent": kept(lambda: CostAware(c, full_info=False)),
        "skip persistent": kept(lambda: CostAware(c, full_info=False, plain_ratio=p, explore=0.02))}
    rules |= {"tuned threshold or plain": rules[tuned], "fixed best k": rules[f"k={best_k}"], "best threshold": rules[f"t={best_t}"]}
    return {name: np.array([features(stats).sum(0) @ w] * 2) for name, stats in rules.items()}


def wallclock_result(path, log_dir, every, n_boot, dev_tuned, frozen_cost):
    """The comparisons on measured per-prompt times of the timing passes after the first, with sensitivities and replay predictions."""
    path = Path(path)
    data = json.load(open(path))
    by_prompt = {log["prompt"]: log for log in [torch.load(f, weights_only=True) for f in sorted(Path(log_dir).glob("*.pt"))][::every]}
    logs = [by_prompt[p] for p in data["prompts"]]
    n = len(logs)
    domains = np.array([log["domain"] for log in logs])
    # files from the pilot predate same-node tuning and per-pass orders
    best_t = data.get("best_t") or float(next(k for k in data["raw"] if k.startswith("threshold")).split()[1])
    best_k, tuned = data.get("best_k", 3), data.get("tuned", dev_tuned)
    names = {"skip persistent": "cost-aware + skip", "cost-aware persistent": "cost-aware", "plain": "plain", "hf reset": "hf refit",
             "hf persistent": "hf refit, persistent", "fixed best k": f"fixed k={best_k}", "best threshold": f"threshold {best_t}",
             "tuned threshold or plain": "plain" if tuned == "plain" else f"threshold {tuned[2:]}"}
    table = lambda key: {ours: np.array(data[key][theirs], dtype=float).reshape(-1, n) for ours, theirs in names.items()}
    seconds, lengths = table("raw"), table("lengths")
    idx, _ = stratified_indices(domains, n_boot)
    # bf16 outputs can differ between rules, so rules are compared on time per generated token
    rate = lambda sec, length, passes: gains({name: sec[name][passes].mean(0)[idx].sum(1) / length[name][passes].mean(0)[idx].sum(1) for name in names})
    # the first pass differs from later ones for reasons not yet explained (pilot: drafting rules up to 21% slower per token), so it is dropped
    kept = slice(1, None)
    measured = rate(seconds, lengths, kept)
    for name, g in rate(seconds, lengths, slice(None)).items():
        measured[name]["with_pass_1"] = {k: g[k] for k in ("point", "lower_one_sided")}
    # the learners' own cpu time (hf refit kept across requests reruns its roc fit on a growing history)
    # pilot files store counts as one flat list, later files as passes x prompts
    flat = lambda rows: [c for row in rows for c in (row if isinstance(row, list) else [row])]
    update = {ours: np.array([c.get("update_s", 0.0) for c in flat(data["counts"][theirs])]).reshape(-1, n) for ours, theirs in names.items()}
    for name, g in rate({k: seconds[k] - update[k] for k in names}, lengths, kept).items():
        measured[name]["update_time_removed"] = {k: g[k] for k in ("point", "lower_one_sided")}
    # the bootstrap is over prompts only, so each pass's point estimate shows the timing noise it leaves out
    for p in range(seconds["plain"].shape[0]):
        for name, g in gains({name: np.array([seconds[name][p].sum() / lengths[name][p].sum()] * 2) for name in names}).items():
            measured[name].setdefault("per_pass", []).append(g["point"])
    # per comparison, the prompts where the rule and its comparators produced the same text in every kept pass
    if "hashes" in data:
        text = {ours: np.array(data["hashes"][theirs])[kept] for ours, theirs in names.items()}
        for rule, comps in COMPARISONS:
            key = f"{rule} vs {' or '.join(comps)}"
            if key in measured:
                same = np.all([text[c] == text[rule] for c in comps], axis=(0, 1))
                sub = {name: np.array([seconds[name][kept].mean(0)[same].sum() / max(lengths[name][kept].mean(0)[same].sum(), 1)] * 2) for name in [rule] + comps}
                measured[key]["identical_outputs_only"] = dict(prompts=int(same.sum()), point=gains(sub)[key]["point"] if same.any() else None)
    order = data.get("orders", [list(range(n))])[-1]
    fresh = fit(clean_rows(json.load(open(path.with_name(path.name.replace("wallclock_", "cost_"))))["rows"]))
    frozen = fit(clean_rows(json.load(open(frozen_cost))["rows"]))
    for label, cost in [("predicted_same_node_costs", fresh), ("predicted_frozen_costs", frozen)]:
        for name, g in gains(predicted_times(logs, cost, tuned, best_k, best_t, order)).items():
            if name in measured:
                measured[name][label] = g["point"]
    skip_counts = flat(data["counts"]["cost-aware + skip"])[-n:]
    return dict(comparisons=measured, mismatched=data["mismatched"], tuned=tuned, best_k=best_k, best_t=best_t,
                identity_with_plain={theirs: float(np.mean(np.array(data["hashes"][theirs])[kept] == np.array(data["hashes"]["plain"])[kept]))
                                     for theirs in names.values()} if "hashes" in data else None,
                length_over_plain={theirs: float(lengths[ours][kept].sum() / lengths["plain"][kept].sum()) for ours, theirs in names.items()},
                skip_rule_counts={"drafting rounds": sum(c["rounds"] - c.get("skipped", 0) for c in skip_counts),
                                  **{k: sum(c.get(k, 0) for c in skip_counts) for k in ("drafted", "skipped", "cacheless")}},
                rate_error={n: np.mean(r["per_pass"][1:]) / r["predicted"] - 1 for n, r in data["result"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-dir", default="data/cost")
    parser.add_argument("--log-dir", default="data/logs")
    parser.add_argument("--tuned", default=None, help="development output whose tuned choices and groups are reused")
    parser.add_argument("--boot", type=int, default=10000)
    parser.add_argument("--wallclock", nargs="*", default=[], help="wallclock.py outputs named wallclock_<gpu>_<target>.json, beside their cost_ files")
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    # groups ("speculation pays" or not) and tuned choices are fixed on development logs
    dev = json.load(open(args.tuned)) if args.tuned else None
    if args.wallclock:
        results = {}
        for path in args.wallclock:
            setup = Path(path).stem.split("_", 1)[1]
            results[setup] = wallclock_result(path, Path(args.log_dir) / setup.split("_", 1)[1], args.every, args.boot,
                                              dev["tuned"][setup], Path(args.cost_dir) / f"{setup}.json")
            results[setup]["speculation_pays"] = dev["setups"][setup]["speculation_pays"]
    else:
        by_target = {}
        for path in sorted(Path(args.cost_dir).glob("*.json")):
            by_target.setdefault(path.stem.split("_", 1)[1], []).append(path)
        jobs = [(t, Path(args.log_dir) / t, paths, args.tuned, args.boot) for t, paths in by_target.items()]
        with Pool(len(jobs)) as pool:
            results = {k: v for part in pool.map(run_target, jobs) for k, v in part.items()}
        for name in results if dev else []:
            results[name]["speculation_pays"] = dev["setups"][name]["speculation_pays"]
    summary = verdicts(results)
    for label, v in summary.items():
        print(f"{label} {v['comparison']} > {v['margin']:+.0%}: {v['passed']}/{v['setups']} setups pass" + (f", failed: {v['failed']}" if v["failed"] else "") + (" (supported)" if v["supported"] else ""))
    json.dump(dict(setups=results, tuned={name: r["tuned"] for name, r in results.items() if "tuned" in r},
                   ucb_bonus={name: r["ucb_bonus"] for name, r in results.items() if "ucb_bonus" in r}, hypotheses=summary),
              open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Wall-clock check: time the main rules in real hf assisted generation and compare with replay plus cost model."""

import argparse
import hashlib
import json
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .analysis import orders
from .cost import fit, sync
from .gate import MAX_DRAFT, THRESHOLDS, seconds, totals
from .hf_rule import use_rule
from .logs import DRAFTER, GREEDY, TARGET, align_vocab, default_device, encode, load
from .policies import CostAware, HFRefit
from .replay import StaticThreshold, replay


def run(target, drafter, ids, max_new_tokens, device, cap=20, threshold=0.0, rule=None):
    counts = dict(rounds=0, drafted=0)
    kwargs = dict(attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, **GREEDY)
    if cap:
        drafter.generation_config.num_assistant_tokens = cap
        drafter.generation_config.num_assistant_tokens_schedule = "constant"
        drafter.generation_config.assistant_confidence_threshold = threshold
        kwargs["assistant_model"] = drafter
    sync(device)
    t = time.perf_counter()
    if rule is not None:
        with use_rule(rule, counts):
            out = target.generate(ids, **kwargs)
    else:
        out = target.generate(ids, **kwargs)
    sync(device)
    return out[0, ids.shape[1] :].cpu(), time.perf_counter() - t, counts


def tune(logs, cost, max_new_tokens):
    """The fastest fixed draft length, fixed threshold, and threshold-or-plain choice on development logs under this node's costs."""
    timed = lambda make, cap=MAX_DRAFT: seconds(np.array([totals(replay(log, max_new_tokens, make(), cap=cap)) for log in logs]), cost).sum()
    by_k = {k: timed(lambda: StaticThreshold(0.0), cap=k) for k in range(1, 9)}
    by_t = {t: timed(lambda t=t: StaticThreshold(t)) for t in THRESHOLDS}
    plain = cost["plain_per_token"] * sum(len(log["gen"]) for log in logs)
    best_k, best_t = min(by_k, key=by_k.get), min(by_t, key=by_t.get)
    return best_k, best_t, "plain" if plain <= by_t[best_t] else f"t={best_t}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="data/logs/gate")
    parser.add_argument("--tune-logs", required=True, help="development logs on which this node's best k and threshold are chosen")
    parser.add_argument("--cost", default="data/cost.json")
    parser.add_argument("--every", type=int, default=3, help="use every n-th logged prompt")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", default="data/wallclock.json")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--drafter", default=DRAFTER)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = parser.parse_args()

    logs = [torch.load(p, weights_only=True) for p in sorted(Path(args.logs).glob("*.pt"))][:: args.every]
    # prompt files are grouped by domain; each pass sees its own fixed shuffled order, so persistent rules are timed in several orders
    pass_orders = orders(len(logs), args.passes)
    # refit from the stored timed runs so files written before the warm-up fix use their clean repeat
    from .summary import clean_rows
    cost = fit(clean_rows(json.load(open(args.cost))["rows"]))
    c = cost["per_draft"] / cost["per_round"]
    p_ratio = cost["plain_per_token"] / cost["per_round"]
    # the baselines are tuned with the same node's costs that rules 6 and 7 receive
    dev = [torch.load(p, weights_only=True) for p in sorted(Path(args.tune_logs).glob("*.pt"))]
    # a missing or partial development log folder would otherwise tune on nothing and pick k=1, t=0.05, plain
    assert len(dev) == 48, f"expected the 48 development logs in {args.tune_logs}, found {len(dev)}"
    best_k, best_t, tuned = tune(dev, cost, args.max_new_tokens)
    print(f"tuned on development logs: k={best_k}, threshold {best_t}, threshold or plain: {tuned}", flush=True)
    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target, drafter = load(args.target, args.device, dtype), load(args.drafter, args.device, dtype)
    align_vocab(target, drafter, args.target, args.drafter)

    # predictions from replay on the same prompts, persistent rules in the last pass's order
    timed = lambda rule, cap=MAX_DRAFT, order=range(len(logs)): seconds(np.array([totals(replay(logs[i], args.max_new_tokens, rule, cap=cap)) for i in order]), cost).sum()
    last = pass_orders[-1]
    predicted = {
        "plain": cost["plain_per_token"] * sum(len(log["gen"]) for log in logs),
        f"fixed k={best_k}": timed(StaticThreshold(0.0), cap=best_k),
        "hf refit": sum(timed(HFRefit(), order=[i]) for i in range(len(logs))),
        "hf refit, persistent": timed(HFRefit(), order=last),
        f"threshold {best_t}": timed(StaticThreshold(best_t)),
        "cost-aware": timed(CostAware(c, full_info=False), order=last),
        "cost-aware + skip": timed(CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02), order=last),
    }

    # gpu runs are much slower until each setting has run once at full length, so warm every setting up
    warm = encode(tokenizer, logs[0]["prompt"], args.device)
    for cfg in [dict(cap=0), dict(cap=best_k), dict(threshold=0.4), dict(rule=HFRefit()), dict(rule=StaticThreshold(best_t)),
                dict(rule=CostAware(c, full_info=False)), dict(rule=CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.5))]:
        run(target, drafter, warm, args.max_new_tokens, args.device, **cfg)
    # per rule, a passes x prompts table indexed by prompt position in `logs`
    measured = {name: np.zeros((args.passes, len(logs))) for name in predicted}
    # bf16 outputs can differ between rules, so each run's own length is kept for a per-rule token rate, and a hash of its text
    lengths = {name: np.zeros((args.passes, len(logs)), dtype=int) for name in predicted}
    hashes = {name: [[""] * len(logs) for _ in range(args.passes)] for name in predicted}
    counts = {name: [[{}] * len(logs) for _ in range(args.passes)] for name in predicted}
    mismatched = 0
    for p, order in enumerate(pass_orders):
        live, live_hf = CostAware(c, full_info=False), HFRefit()
        live_skip = CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02)
        for j, i in enumerate(order):
            ids = encode(tokenizer, logs[i]["prompt"], args.device)
            configs = {
                "plain": dict(cap=0),
                f"fixed k={best_k}": dict(cap=best_k),
                "hf refit": dict(threshold=0.4),
                "hf refit, persistent": dict(rule=live_hf),
                f"threshold {best_t}": dict(rule=StaticThreshold(best_t)),
                "cost-aware": dict(rule=live),
                "cost-aware + skip": dict(rule=live_skip),
            }
            names = list(configs)
            # a fresh seeded rule order per prompt, so machine drift and whatever state the previous run leaves spread evenly over rules
            random.Random(1000 * p + j).shuffle(names)
            for name in names:
                text, dt, n = run(target, drafter, ids, args.max_new_tokens, args.device, **configs[name])
                mismatched += not torch.equal(text, logs[i]["gen"])
                measured[name][p, i], lengths[name][p, i], counts[name][p][i] = dt, len(text), n
                hashes[name][p][i] = hashlib.sha256(text.numpy().tobytes()).hexdigest()[:16]
        print(f"pass {p + 1} done", flush=True)

    tokens = sum(len(log["gen"]) for log in logs)
    print(f"{len(logs)} prompts, {tokens} tokens, {mismatched} runs differ from the logged fp32 greedy text")
    print(f"{'rule':16s} {'measured tok/s':>15s} {'predicted tok/s':>16s} {'error':>7s}")
    result = {}
    for name in predicted:
        per_pass = lengths[name].sum(1) / measured[name].sum(1)
        pr = tokens / predicted[name]
        result[name] = dict(predicted=pr, per_pass=per_pass.tolist())
        print(f"{name:16s} {per_pass[-1]:15.2f} {pr:16.2f} {per_pass[-1] / pr - 1:+7.1%}   per pass {[round(x, 2) for x in per_pass]}")
    json.dump(dict(result=result, mismatched=mismatched, raw={k: v.tolist() for k, v in measured.items()},
                   lengths={k: v.tolist() for k, v in lengths.items()}, hashes=hashes, counts=counts, orders=pass_orders,
                   prompts=[log["prompt"] for log in logs], tuned=tuned, best_k=best_k, best_t=best_t,
                   target=args.target, dtype=args.dtype, device=args.device, host=socket.gethostname(),
                   gpu=torch.cuda.get_device_name() if args.device == "cuda" else None), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

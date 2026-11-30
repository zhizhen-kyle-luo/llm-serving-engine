"""Wall-clock check: time the main rules in real hf assisted generation and compare with replay plus cost model."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .cost import sync
from .gate import seconds, totals
from .hf_rule import use_rule
from .logs import DRAFTER, GREEDY, TARGET, default_device, encode, load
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
    return out[0, ids.shape[1] :].cpu(), time.perf_counter() - t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="data/logs/gate")
    parser.add_argument("--cost", default="data/cost.json")
    parser.add_argument("--every", type=int, default=3, help="use every n-th logged prompt")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", default="data/wallclock.json")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    logs = [torch.load(p, weights_only=True) for p in sorted(Path(args.logs).glob("*.pt"))][:: args.every]
    cost = json.load(open(args.cost))["fit"]
    c = cost["per_draft"] / cost["per_round"]
    tokenizer = AutoTokenizer.from_pretrained(TARGET)
    target, drafter = load(TARGET, args.device), load(DRAFTER, args.device)
    best_t = 0.75

    # predictions from replay on the same prompts, in the same order, with a persistent cost-aware rule
    ca = CostAware(c, full_info=False)
    predicted = {
        "plain": cost["plain_per_token"] * sum(len(log["gen"]) for log in logs),
        "fixed k=3": seconds(np.array([totals(replay(log, args.max_new_tokens, StaticThreshold(0.0), cap=3)) for log in logs]), cost).sum(),
        "hf refit": seconds(np.array([totals(replay(log, args.max_new_tokens, HFRefit())) for log in logs]), cost).sum(),
        f"threshold {best_t}": seconds(np.array([totals(replay(log, args.max_new_tokens, StaticThreshold(best_t))) for log in logs]), cost).sum(),
        "cost-aware": seconds(np.array([totals(replay(log, args.max_new_tokens, ca)) for log in logs]), cost).sum(),
    }

    run(target, drafter, encode(tokenizer, logs[0]["prompt"], args.device), 32, args.device)  # warm-up
    measured = {name: [] for name in predicted}
    identical = True
    for p in range(args.passes):
        live = CostAware(c, full_info=False)
        for i, log in enumerate(logs):
            ids = encode(tokenizer, log["prompt"], args.device)
            configs = {
                "plain": dict(cap=0),
                "fixed k=3": dict(cap=3),
                "hf refit": dict(threshold=0.4),
                f"threshold {best_t}": dict(rule=StaticThreshold(best_t)),
                "cost-aware": dict(rule=live),
            }
            names = list(configs)
            # rotate the order each prompt so drift in machine speed spreads evenly over rules
            names = names[(i + p) % len(names) :] + names[: (i + p) % len(names)]
            for name in names:
                text, dt = run(target, drafter, ids, args.max_new_tokens, args.device, **configs[name])
                identical &= torch.equal(text, log["gen"])
                measured[name].append(dt)
        print(f"pass {p + 1} done", flush=True)

    tokens = sum(len(log["gen"]) for log in logs)
    print(f"{len(logs)} prompts, {tokens} tokens, outputs identical to logged greedy text: {identical}")
    print(f"{'rule':16s} {'measured tok/s':>15s} {'predicted tok/s':>16s} {'error':>7s}")
    result = {}
    for name in predicted:
        per_pass = np.array(measured[name]).reshape(args.passes, len(logs)).sum(1)
        m = tokens / per_pass.mean()
        pr = tokens / predicted[name]
        result[name] = dict(measured=m, predicted=pr, per_pass=(tokens / per_pass).tolist())
        print(f"{name:16s} {m:15.2f} {pr:16.2f} {m / pr - 1:+7.1%}   per pass {[round(x, 2) for x in tokens / per_pass]}")
    json.dump(dict(result=result, identical=identical, raw=measured), open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()

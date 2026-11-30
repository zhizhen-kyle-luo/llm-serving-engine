"""Wall-clock cost model for replay: time of a call = per-call cost + per-round cost * rounds + per-draft-token cost * drafted.

Fitted from timed runs of real hf assisted generation with several draft settings, so overheads that a
forward-pass microbenchmark would miss (python, cache rollback, the confidence check) are included.
"""

import argparse
import json
import platform
import socket
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.generation.candidate_generator import AssistedCandidateGenerator

from .logs import DRAFTER, GREEDY, TARGET, align_vocab, default_device, encode, load

SETTINGS = [(1, 0.0), (2, 0.0), (4, 0.0), (8, 0.0), (16, 0.0), (20, 0.4)]


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def timed_runs(target, drafter, tokenizer, prompts, max_new_tokens, device):
    counts = {}
    get_candidates = AssistedCandidateGenerator.get_candidates

    def counting(self, input_ids, **kwargs):
        out = get_candidates(self, input_ids, **kwargs)
        counts["rounds"] += 1
        counts["drafted"] += out[0].shape[-1] - input_ids.shape[-1]
        return out

    AssistedCandidateGenerator.get_candidates = counting
    rows = []
    try:
        for prompt in prompts:
            ids = encode(tokenizer, prompt, device)
            for cap, threshold in [(0, 0.0)] + SETTINGS:
                counts.update(rounds=0, drafted=0)
                kwargs = dict(attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, **GREEDY)
                if cap:
                    drafter.generation_config.num_assistant_tokens = cap
                    drafter.generation_config.num_assistant_tokens_schedule = "constant"
                    drafter.generation_config.assistant_confidence_threshold = threshold
                    kwargs["assistant_model"] = drafter
                sync(device)
                t = time.perf_counter()
                out = target.generate(ids, **kwargs)
                sync(device)
                rows.append(dict(cap=cap, threshold=threshold, tokens=out.shape[1] - ids.shape[1],
                                 rounds=counts["rounds"], drafted=counts["drafted"], seconds=time.perf_counter() - t))
                print(json.dumps(rows[-1]), flush=True)
    finally:
        AssistedCandidateGenerator.get_candidates = get_candidates
    return rows


def fit(rows):
    """Least-squares costs in seconds: plain decoding per token, and assisted per call, per round, per drafted token."""
    # the first repeat can still carry warm-up effects, so fit on the last repeat when there are several
    last = max(r.get("repeat", 0) for r in rows)
    rows = [r for r in rows if r.get("repeat", 0) == last]
    plain = [r for r in rows if r["cap"] == 0]
    per_token = sum(r["seconds"] for r in plain) / sum(r["tokens"] for r in plain)
    assisted = [r for r in rows if r["cap"] > 0]
    x = np.array([[1, r["rounds"], r["drafted"]] for r in assisted], dtype=float)
    y = np.array([r["seconds"] for r in assisted])
    (per_call, per_round, per_draft), *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ np.array([per_call, per_round, per_draft])
    return dict(plain_per_token=per_token, per_call=per_call, per_round=per_round, per_draft=per_draft,
                cost_ratio=per_draft / per_round, max_rel_error=float(np.max(np.abs(pred - y) / y)),
                median_rel_error=float(np.median(np.abs(pred - y) / y)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="prompts/gate.json")
    parser.add_argument("--per-domain", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", default="data/cost.json")
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--drafter", default=DRAFTER)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target, drafter = load(args.target, args.device, dtype), load(args.drafter, args.device, dtype)
    align_vocab(target, drafter, args.target, args.drafter)
    # use the last prompts of each domain for timing; warm up on the first
    prompts = [p for ps in json.load(open(args.prompts)).values() for p in ps[-args.per_domain :]]
    # gpu runs are several times slower until every setting has run once at full length, so warm all of them up
    timed_runs(target, drafter, tokenizer, prompts[:2], args.max_new_tokens, args.device)
    rows = []
    for repeat in range(args.repeats):
        rows += [dict(r, repeat=repeat) for r in timed_runs(target, drafter, tokenizer, prompts, args.max_new_tokens, args.device)]
    result = dict(fit=fit(rows), rows=rows, device=args.device, max_new_tokens=args.max_new_tokens,
                  target=args.target, drafter=args.drafter, dtype=args.dtype,
                  gpu=torch.cuda.get_device_name() if args.device == "cuda" else args.device,
                  # host cpu matters: hf eager decoding of small models is limited by per-step overhead
                  host=socket.gethostname(), cpu=platform.processor() or platform.machine())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps(result["fit"], indent=1))


if __name__ == "__main__":
    main()

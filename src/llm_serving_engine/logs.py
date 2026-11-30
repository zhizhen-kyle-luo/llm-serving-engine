"""Acceptance logs for exact offline replay of draft-length rules.

Under greedy decoding the target's output does not depend on how drafting is
controlled, so one log per prompt lets any stopping rule be replayed exactly.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAFTER = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
# hf assisted generation drafts at most 20 tokens per round by default
MAX_DRAFT = 20
# the cached qwen generation configs set sampling and repetition_penalty=1.1, which would break exact replay
GREEDY = dict(do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)


def load(name, device, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()


def align_vocab(target, drafter, target_name, drafter_name):
    """Let hf pair models whose tokenizers are identical but whose embedding tables are padded to different sizes.

    Qwen2.5-7B pads its vocabulary to 152064 rows against 151936 for the smaller sizes, and hf then refuses
    assisted generation as if the tokenizers differed. Greedy verification compares token ids only, so
    matching the config value is enough once the tokenizers are confirmed identical.
    """
    if target.config.vocab_size == drafter.config.vocab_size:
        return
    assert AutoTokenizer.from_pretrained(target_name).get_vocab() == AutoTokenizer.from_pretrained(drafter_name).get_vocab()
    drafter.config.vocab_size = target.config.vocab_size


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(tokenizer, prompt, device):
    messages = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    return ids["input_ids"].to(device)


@torch.no_grad()
def greedy_text(target, prompt_ids, max_new_tokens):
    out = target.generate(prompt_ids, attention_mask=torch.ones_like(prompt_ids), max_new_tokens=max_new_tokens, **GREEDY)
    return out[0, prompt_ids.shape[1] :]


@torch.no_grad()
def teacher_forced(model, prompt_ids, gen):
    """Per generated position: the model's argmax, its probability, and its top-2 logit margin, given the true prefix."""
    seq = torch.cat([prompt_ids[0], gen]).unsqueeze(0)
    logits = model(seq).logits[0, prompt_ids.shape[1] - 1 : -1].float()
    top2 = logits.topk(2, dim=-1)
    probs = logits.softmax(-1)
    return top2.indices[:, 0], probs.gather(-1, top2.indices[:, :1])[:, 0], top2.values[:, 0] - top2.values[:, 1]


@torch.no_grad()
def off_path_rollouts(drafter, prompt_ids, gen, draft_tok, positions, eos_ids, batch_size=32):
    """Drafter's free-running confidences after its own wrong guess at each position.

    A confidence rule keeps drafting after an unseen mismatch, and how long it keeps going decides the
    round's cost. That continuation depends only on the true text before the mismatch plus the wrong
    token, so one rollout per mismatch position serves every round that hits it.
    Returns, per position, the confidences and tokens of up to MAX_DRAFT - 1 further drafts (shorter if the drafter emits eos).
    """
    rollouts, tokens = {}, {}
    pad = eos_ids[0]
    for start in range(0, len(positions), batch_size):
        chunk = positions[start : start + batch_size]
        seqs = [torch.cat([prompt_ids[0], gen[:i], draft_tok[i : i + 1]]) for i in chunk]
        width = max(len(s) for s in seqs)
        # left padding keeps every sequence's last token aligned for batched generation
        ids = torch.full((len(seqs), width), pad, device=gen.device)
        mask = torch.zeros_like(ids)
        for row, s in enumerate(seqs):
            ids[row, width - len(s) :] = s
            mask[row, width - len(s) :] = 1
        out = drafter.generate(
            ids, attention_mask=mask, max_new_tokens=MAX_DRAFT - 1, output_scores=True,
            return_dict_in_generate=True, eos_token_id=eos_ids, pad_token_id=pad, **GREEDY,
        )
        conf = torch.stack(out.scores, 1).float().softmax(-1).max(-1).values
        new = out.sequences[:, width:]
        for row, i in enumerate(chunk):
            n = new.shape[1]
            hits = [j for j in range(n) if new[row, j].item() in eos_ids]
            # the eos token itself is drafted, so its confidence counts; nothing after it does
            n = hits[0] + 1 if hits else n
            rollouts[i] = conf[row, :n].cpu()
            tokens[i] = new[row, :n].cpu()
    return rollouts, tokens


def build_log(target, drafter, tokenizer, prompt, max_new_tokens, device):
    prompt_ids = encode(tokenizer, prompt, device)
    gen = greedy_text(target, prompt_ids, max_new_tokens)
    draft_tok, draft_conf, draft_margin = teacher_forced(drafter, prompt_ids, gen)
    target_tok, _, target_margin = teacher_forced(target, prompt_ids, gen)
    match = draft_tok == gen
    eos_ids = target.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    mismatches = torch.nonzero(~match).flatten().tolist()
    rollouts, rollout_tokens = off_path_rollouts(drafter, prompt_ids, gen, draft_tok, mismatches, eos_ids)
    return dict(
        prompt=prompt,
        prompt_len=prompt_ids.shape[1],
        eos_ids=eos_ids,
        gen=gen.cpu(),
        draft_tok=draft_tok.cpu(),
        draft_conf=draft_conf.cpu(),
        match=match.cpu(),
        draft_margin=draft_margin.cpu(),
        target_margin=target_margin.cpu(),
        # batched teacher forcing should reproduce the target's own greedy tokens; disagreements flag near-ties
        target_consistent=(target_tok == gen).cpu(),
        rollouts=rollouts,
        rollout_tokens=rollout_tokens,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="prompts/gate.json")
    parser.add_argument("--out", default="data/logs/gate")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--drafter", default=DRAFTER)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target, drafter = load(args.target, args.device, dtype), load(args.drafter, args.device, dtype)
    align_vocab(target, drafter, args.target, args.drafter)
    prompts = [(domain, p) for domain, ps in json.load(open(args.prompts)).items() for p in ps][: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, (domain, prompt) in enumerate(prompts):
        path = out / f"{k:03d}.pt"
        if path.exists():
            continue
        t = time.perf_counter()
        log = build_log(target, drafter, tokenizer, prompt, args.max_new_tokens, args.device)
        log["domain"] = domain
        torch.save(log, path)
        print(f"{k:03d} {domain:8s} tokens={len(log['gen'])} accept={log['match'].float().mean():.2f} "
              f"target_consistent={log['target_consistent'].float().mean():.3f} {time.perf_counter() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()

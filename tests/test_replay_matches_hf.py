"""Replay on a log must reproduce real hf assisted generation round by round (needs the cached qwen models)."""

import os
from unittest.mock import patch

import pytest
import torch
from transformers import AutoTokenizer
from transformers.generation.candidate_generator import AssistedCandidateGenerator

from llm_serving_engine.logs import DRAFTER, GREEDY, TARGET, align_vocab, build_log, default_device, encode, load
from llm_serving_engine.policies import CostAware, HFRefit
from llm_serving_engine.replay import StaticThreshold, replay

DEVICE = default_device()
MAX_NEW = 64
# the third prompt ends by eos well inside the budget, which exercises the end-of-sequence path
PROMPTS = ["Write a Python function that merges two sorted lists.", "Write a poem about the first snow of winter.",
           "What is the capital of France? Answer with one word."]
# override to check other model pairs and precisions, for example on the cluster
TARGET = os.environ.get("REPLAY_TARGET", TARGET)
DTYPE = getattr(torch, os.environ.get("REPLAY_DTYPE", "float32"))


@pytest.fixture(scope="module")
def setup():
    tokenizer = AutoTokenizer.from_pretrained(TARGET)
    target, drafter = load(TARGET, DEVICE, DTYPE), load(DRAFTER, DEVICE, DTYPE)
    align_vocab(target, drafter, TARGET, DRAFTER)
    logs = [build_log(target, drafter, tokenizer, p, MAX_NEW, DEVICE) for p in PROMPTS]
    return tokenizer, target, drafter, logs


def hf_rounds(target, drafter, prompt_ids, cap, threshold):
    """Run real assisted generation and record (drafted, accepted) for every round."""
    rounds = []
    get_candidates = AssistedCandidateGenerator.get_candidates
    update = AssistedCandidateGenerator.update_candidate_strategy

    def recording_get(self, input_ids, **kwargs):
        out = get_candidates(self, input_ids, **kwargs)
        rounds.append([out[0].shape[-1] - input_ids.shape[-1], 0])
        return out

    def recording_update(self, input_ids, scores, num_matches):
        rounds[-1][1] = int(num_matches)
        return update(self, input_ids, scores, num_matches)

    drafter.generation_config.num_assistant_tokens = cap
    drafter.generation_config.num_assistant_tokens_schedule = "constant"
    drafter.generation_config.assistant_confidence_threshold = threshold
    AssistedCandidateGenerator.get_candidates = recording_get
    AssistedCandidateGenerator.update_candidate_strategy = recording_update
    try:
        out = target.generate(prompt_ids, attention_mask=torch.ones_like(prompt_ids), assistant_model=drafter,
                              max_new_tokens=MAX_NEW, **GREEDY)
    finally:
        AssistedCandidateGenerator.get_candidates = get_candidates
        AssistedCandidateGenerator.update_candidate_strategy = update
    return out[0, prompt_ids.shape[1] :].cpu(), [tuple(r) for r in rounds]


@pytest.mark.parametrize("cap,threshold,refit", [(1, 0.0, False), (4, 0.0, False), (8, 0.0, False), (20, 0.4, False), (20, 0.4, True)])
def test_replay_matches_hf(setup, cap, threshold, refit):
    tokenizer, target, drafter, logs = setup
    for log in logs:
        # hf refits the threshold only when scikit-learn is importable; hide it to get the static rule
        with patch("transformers.generation.candidate_generator.is_sklearn_available", lambda: refit):
            text, rounds = hf_rounds(target, drafter, encode(tokenizer, log["prompt"], DEVICE), cap, threshold)
        assert torch.equal(text, log["gen"]), "assisted output differs from plain greedy"
        rule = HFRefit(threshold) if refit else StaticThreshold(threshold)
        assert replay(log, MAX_NEW, rule, cap=cap) == rounds


# a cheap plain step (plain_ratio 0.3) makes skipping attractive often enough that both skipped and drafting rounds occur
@pytest.mark.parametrize("make", [lambda: CostAware(0.38, full_info=False, plain_ratio=0.3, explore=0.3), HFRefit],
                         ids=["cost-aware with skipping", "hf refit kept across requests"])
def test_rule_inside_hf_matches_replay(setup, make):
    """A rule plugged into the real loop must make the same rounds as its replay, with state carried across prompts."""
    from llm_serving_engine.hf_rule import use_rule

    tokenizer, target, drafter, logs = setup
    live_rule, replay_rule = make(), make()
    all_rounds = []
    # the third prompt must end by eos inside the budget
    assert len(logs[2]["gen"]) < MAX_NEW
    for log in logs:
        with use_rule(live_rule):
            text, rounds = hf_rounds(target, drafter, encode(tokenizer, log["prompt"], DEVICE), 20, 0.0)
        assert torch.equal(text, log["gen"])
        assert replay(log, MAX_NEW, replay_rule) == rounds
        all_rounds.extend(rounds)
    assert any(d > 0 for d, _ in all_rounds)
    if hasattr(live_rule, "skip"):
        assert any(d == 0 for d, _ in all_rounds)

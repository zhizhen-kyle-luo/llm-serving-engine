"""Run a replay stopping rule inside real hf assisted generation, to check replay predictions against wall-clock time."""

import time
from contextlib import contextmanager

import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
    _prepare_attention_mask,
    _prepare_position_ids,
)


class RuleStop(StoppingCriteria):
    """Ends the drafter's generate call when the rule says stop after the token just drafted."""

    def __init__(self, rule):
        self.rule, self.confs = rule, []

    def __call__(self, input_ids, scores, **kwargs):
        # scores holds one logits tensor per drafted token so far; the last one is the token just drafted
        self.confs.append(scores[-1].float().softmax(-1).max(-1).values[0].item())
        return torch.full((input_ids.shape[0],), self.rule.stop(self.confs), dtype=torch.bool, device=input_ids.device)


@contextmanager
def use_rule(rule, counts=None):
    """Patch AssistedCandidateGenerator so drafting stops by `rule`, which learns from drafted tokens only.

    The drafter's own confidence stop and hf's threshold refit must be off (assistant_confidence_threshold = 0),
    otherwise they would act alongside the rule.
    """
    prepare = AssistedCandidateGenerator._prepare_generation_args
    update = AssistedCandidateGenerator.update_candidate_strategy
    get_candidates = AssistedCandidateGenerator.get_candidates
    stop = RuleStop(rule)

    def patched_get(self, input_ids, **kwargs):
        stop.confs = []
        # a skipped round returns no candidates, so the target takes one plain step. hf's assistant cache
        # bookkeeping assumes the drafter saw every round, so drop its cache and let the next drafting
        # round rebuild it from the full text (one extra drafter pass after each run of skipped rounds)
        if hasattr(rule, "skip") and self._calculate_new_tokens(input_ids)[1] > 0 and rule.skip():
            self.assistant_kwargs.pop("cache", None)
            if counts is not None:
                counts["skipped"] = counts.get("skipped", 0) + 1
            return input_ids, None
        if self.assistant_kwargs.get("cache") is None:
            # includes each call's first drafting round, which has no cache yet either
            if counts is not None:
                counts["cacheless"] = counts.get("cacheless", 0) + 1
            # without a cache hf skips its per-round mask and position update, so bring them to the full length here
            is_enc_dec = self.assistant_model.config.is_encoder_decoder
            self.assistant_kwargs = _prepare_attention_mask(self.assistant_kwargs, input_ids.shape[-1], is_enc_dec)
            self.assistant_kwargs = _prepare_position_ids(self.assistant_kwargs, input_ids.shape[-1], is_enc_dec)
        return get_candidates(self, input_ids, **kwargs)

    def patched_prepare(self, input_ids, min_new_tokens, max_new_tokens):
        args = prepare(self, input_ids, min_new_tokens, max_new_tokens)
        args["stopping_criteria"] = StoppingCriteriaList([stop])
        return args

    def patched_update(self, input_ids, scores, num_matches):
        t = time.perf_counter()
        rule.update(None, None, stop.confs, int(num_matches))
        if counts is not None:
            # the learner's own cpu time; hf refit kept across requests reruns its roc fit on a growing history
            counts["update_s"] = counts.get("update_s", 0.0) + time.perf_counter() - t
            counts["rounds"] += 1
            counts["drafted"] += len(stop.confs)
        return update(self, input_ids, scores, num_matches)

    AssistedCandidateGenerator._prepare_generation_args = patched_prepare
    AssistedCandidateGenerator.update_candidate_strategy = patched_update
    AssistedCandidateGenerator.get_candidates = patched_get
    try:
        yield
    finally:
        AssistedCandidateGenerator._prepare_generation_args = prepare
        AssistedCandidateGenerator.update_candidate_strategy = update
        AssistedCandidateGenerator.get_candidates = get_candidates

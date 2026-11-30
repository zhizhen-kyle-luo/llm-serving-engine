"""Exact replay of a draft-stopping rule on an acceptance log (see logs.py)."""

from .logs import MAX_DRAFT


class StaticThreshold:
    """Stop after a drafted token whose confidence is below a fixed threshold (hf without scikit-learn)."""

    def __init__(self, threshold):
        self.threshold = threshold

    def stop(self, confs):
        return confs[-1] < self.threshold

    def update(self, log, start, confs, accepted):
        pass


def replay(log, max_new_tokens, rule, cap=MAX_DRAFT):
    """Rounds that hf assisted generation would run on this log under `rule`, as (drafted, accepted) pairs.

    Mirrors AssistedCandidateGenerator: draft up to `cap` tokens, stop after a drafted token when the rule
    says so or the token is eos, and never draft past max_new_tokens - 1 in a round so the target's own
    token always fits. After each round the rule sees the round's start position, the confidences it
    drafted and how many were accepted.
    """
    gen_len, match, conf, rollouts = len(log["gen"]), log["match"], log["draft_conf"], log["rollouts"]
    eos_ids = set(log["eos_ids"])
    rounds, s = [], 0
    while s < gen_len:
        # rules that pick a draft length before drafting (bandits over k) expose round_cap()
        round_cap = rule.round_cap() if hasattr(rule, "round_cap") else cap
        budget = min(round_cap, max_new_tokens - s - 1)
        # rules that may decline to speculate expose skip(); a skipped round is one plain target step
        if hasattr(rule, "skip") and budget > 0 and rule.skip():
            budget = 0
        confs, accepted, on_path, off = [], 0, True, []
        while len(confs) < budget:
            p = s + len(confs)
            if on_path:
                c, is_eos = conf[p].item(), log["draft_tok"][p].item() in eos_ids
                if match[p]:
                    accepted += 1
                else:
                    on_path, off = False, rollouts[p]
            else:
                j = len(confs) - accepted - 1
                if j >= len(off):
                    break
                # rollouts are cut right after eos, so a short rollout ends with eos
                c, is_eos = off[j].item(), j == len(off) - 1 and len(off) < MAX_DRAFT - 1
            confs.append(c)
            if is_eos or rule.stop(confs):
                break
        # hf crops the verified tokens at an accepted eos and counts that eos as the target's own token,
        # so it reports one match fewer (and its refit labels the eos as a miss)
        if accepted and log["draft_tok"][s + accepted - 1].item() in eos_ids:
            accepted -= 1
        rule.update(log, s, confs, accepted)
        rounds.append((len(confs), accepted))
        s += accepted + 1
    return rounds

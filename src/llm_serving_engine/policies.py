"""Draft-stopping rules compared in the study, each with stop(confs) and update(log, start, confs, accepted)."""

import random

import numpy as np
from sklearn.metrics import roc_curve

from .replay import StaticThreshold


class HFRefit(StaticThreshold):
    """Hf transformers' online threshold (AssistedCandidateGenerator.update_candidate_strategy, v5.24.1).

    Labels only the drafted tokens up to the first rejection and refits the threshold every round by
    minimising fpr + 3 * fnr over all samples so far. State starts fresh for each request, as on main.
    """

    def __init__(self, threshold=0.4):
        super().__init__(threshold)
        self.probs, self.matches = [], []

    def update(self, log, start, confs, accepted):
        self.probs.extend(confs)
        self.matches.extend([1] * accepted)
        if len(self.probs) > len(self.matches):
            self.matches.append(0)
        del self.probs[len(self.matches) :]
        if len(self.probs) > 5 and {0, 1}.issubset(self.matches):
            fpr, tpr, thresholds = roc_curve(self.matches, self.probs)
            self.threshold = thresholds[np.argmin(fpr + 3 * (1 - tpr))]


class CostAware:
    """Keep drafting while the expected gain of one more token beats its cost.

    After drafting tokens with confidences c_1..c_j, the chance that all of them are accepted is
    S = q(c_1) * ... * q(c_j), where q maps confidence to acceptance probability. One more token is
    accepted with probability about S * q_next and costs `cost_ratio` target passes; it is worth it while
    S * q_next > throughput * cost_ratio (the ratio objective linearised at the current throughput).
    q is a binned estimate learned online. With full_info, every position the text passes gets a label,
    including the target's extra token, which under greedy decoding arrives at the next round start.
    """

    def __init__(self, cost_ratio, overhead=0.0, bins=20, prior=2.0, full_info=True, plain_ratio=None, explore=0.05, seed=0):
        self.cost_ratio, self.overhead, self.full_info = cost_ratio, overhead, full_info
        # plain_ratio is a plain target step's cost in round units; with it the rule may decline to speculate
        self.plain_ratio, self.explore, self.rng = plain_ratio, explore, random.Random(seed)
        # drafting-round throughput as discounted sums, started optimistically at 3 rounds of twice the plain
        # rate so one unlucky early round cannot switch speculation off; evidence takes over as it decays
        self.skipped = False
        if plain_ratio is not None:
            self.draft_tokens, self.draft_time = 3 * 2 / plain_ratio, 3.0
        self.edges = np.linspace(0, 1, bins + 1)[1:-1]
        centers = (np.arange(bins) + 0.5) / bins
        # start from "confidence is calibrated", worth `prior` observations per bin
        self.hits, self.seen = prior * centers, np.full(bins, prior)
        self.tokens, self.time = 1.0, 1.0

    def q(self, c):
        b = np.searchsorted(self.edges, c)
        return self.hits[b] / self.seen[b]

    def stop(self, confs):
        survive = np.prod([self.q(c) for c in confs])
        q_next = self.hits.sum() / self.seen.sum()
        return survive * q_next <= (self.tokens / self.time) * self.cost_ratio

    def skip(self):
        """Decline to speculate while drafting rounds have produced fewer tokens per unit time than plain steps.

        A plain step's rate is known exactly (one token per plain_ratio), so this is a one-armed bandit:
        only the drafting rate is estimated, from drafting rounds, and a small share of rounds still
        drafts to keep that estimate current.
        """
        self.skipped = False
        if self.plain_ratio is None or self.rng.random() < self.explore:
            return False
        self.skipped = self.draft_tokens / self.draft_time < 1 / self.plain_ratio
        return self.skipped

    def update(self, log, start, confs, accepted):
        if self.skipped or not confs:
            self.tokens += 1
            self.time += self.plain_ratio if self.plain_ratio is not None else 1 + self.overhead
            if self.skipped:
                return
        else:
            spent = 1 + self.overhead + self.cost_ratio * len(confs)
            self.tokens += accepted + 1
            self.time += spent
            if self.plain_ratio is not None:
                self.draft_tokens = 0.98 * self.draft_tokens + accepted + 1
                self.draft_time = 0.98 * self.draft_time + spent
        if self.full_info:
            last = min(start + accepted, len(log["gen"]) - 1)
            labelled = zip(log["draft_conf"][start : last + 1].tolist(), log["match"][start : last + 1].tolist())
        else:
            labelled = zip(confs[: accepted + 1], [1] * accepted + [0])
        for c, m in labelled:
            b = np.searchsorted(self.edges, c)
            self.hits[b] += m
            self.seen[b] += 1


class UCBLength:
    """A UCB1 baseline over fixed draft lengths, including k = 0 (no speculation) when plain_ratio is given.

    Each round picks k by a ratio-of-sums UCB index (tokens produced over time spent with that k) and
    learns only from the k it played. Time is in units of one round, with each draft token costing
    cost_ratio and a plain step (k = 0) costing plain_ratio. Not a reimplementation of BanditSpec or Nightjar.
    """

    def __init__(self, cost_ratio, plain_ratio=None, lengths=range(1, 9), bonus=1.0):
        self.cost_ratio, self.plain_ratio, self.bonus = cost_ratio, plain_ratio, bonus
        self.lengths = ([0] if plain_ratio is not None else []) + list(lengths)
        self.pulls = {k: 0 for k in self.lengths}
        self.tokens = {k: 0.0 for k in self.lengths}
        self.time = {k: 0.0 for k in self.lengths}
        self.k = self.lengths[0]

    def round_cap(self):
        untried = [k for k in self.lengths if self.pulls[k] == 0]
        if untried:
            self.k = untried[0]
            return self.k
        n = sum(self.pulls.values())
        # the bonus is scaled by the best possible rate so it is comparable to observed rates
        scale = (max(self.lengths) + 1) / (1 + self.cost_ratio * max(self.lengths))
        self.k = max(self.lengths, key=lambda k: self.tokens[k] / self.time[k]
                     + self.bonus * scale * np.sqrt(2 * np.log(n) / self.pulls[k]))
        return self.k

    def stop(self, confs):
        return False

    def update(self, log, start, confs, accepted):
        self.pulls[self.k] += 1
        self.tokens[self.k] += accepted + 1
        self.time[self.k] += self.plain_ratio if self.k == 0 else 1 + self.cost_ratio * len(confs)

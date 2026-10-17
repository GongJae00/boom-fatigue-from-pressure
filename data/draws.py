"""Calibration draws: sets of runs on which the statics model is calibrated, shared by every comparison that uses them.

A draw is a sorted tuple of run indices into the study (data/study.py). The pool is the 106 runs of 95, 180 and
278 kg; the two 148 kg runs are never calibration runs.
"""
import numpy as np

BUDGET_SEED = 20261002
POOL_PAYLOADS = (95, 180, 278)
BUDGET_RUNS = (2, 5, 10, 20)


def spread_draw(rng, K, runs_by_payload):
    """K runs spread over the payloads as equally as possible: K // 3 from each, and the remaining K % 3 runs from as
    many payloads drawn at random."""
    base, extra = divmod(K, 3)
    payloads = list(runs_by_payload)
    plus = set(rng.choice(payloads, extra, replace=False)) if extra else set()
    out = []
    for M in payloads:
        k = base + (M in plus)
        if k:
            out += list(rng.choice(runs_by_payload[M], k, replace=False))
    return out


def budget_draws(payload):
    """The draws fixed before the calibration budget was computed, as (K, runs): every pool run alone (K = 1), then
    30 distinct spread draws for each K in BUDGET_RUNS.

    Sets of K runs drawn from the whole pool and from one payload at random precede the spread draws in the stream of
    default_rng(BUDGET_SEED). They are not used, but they are drawn so that the spread draws stay the ones fixed in
    advance."""
    rng = np.random.default_rng(BUDGET_SEED)
    pool = [i for i in range(len(payload)) if payload[i] != 148]
    by_payload = {M: [i for i in pool if payload[i] == M] for M in POOL_PAYLOADS}
    draws = [(1, (i,)) for i in pool]

    for strategy in ("whole pool", "one payload", "spread"):
        for K in BUDGET_RUNS:
            seen = set()
            while len(seen) < 30:
                if strategy == "whole pool":
                    s = rng.choice(pool, K, replace=False)
                elif strategy == "one payload":
                    s = rng.choice(by_payload[rng.choice(POOL_PAYLOADS)], K, replace=False)
                else:
                    s = spread_draw(rng, K, by_payload)
                key = tuple(sorted(int(v) for v in s))
                if key not in seen:
                    seen.add(key)
                    if strategy == "spread":
                        draws.append((K, key))
    return draws


def fresh_spread_draws(payload, seed, K, n):
    """n distinct spread draws of K pool runs from default_rng(seed): a fresh set beside the fixed-in-advance one of
    budget_draws, for checking that its verdict does not depend on the particular draws."""
    rng = np.random.default_rng(seed)
    by_payload = {M: np.flatnonzero(payload == M).tolist() for M in POOL_PAYLOADS}
    draws = []
    while len(draws) < n:
        key = tuple(sorted(int(v) for v in spread_draw(rng, K, by_payload)))
        if key not in draws:
            draws.append(key)
    return draws


def twenty_run_draws(payload):
    """The 30 spread draws of 20 runs among the budget draws, 6 or 7 runs of each pool payload."""
    return [runs for K, runs in budget_draws(payload) if K == 20]

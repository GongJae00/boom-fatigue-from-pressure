"""Calibration draws: random sets of runs on which the map is calibrated, shared by every comparison that uses them.

A draw is a sorted tuple of run indices into the study (data/study.py). The pool is the 106 runs of 95/180/278 kg;
the two 148 kg runs are never calibration runs. The random stream and loop order below fix the budget-curve draws
(seed 20261002), of which the 30 ninety-minute draws are a subset. The light-payload draws
(calibration/light_to_heavy.py) start their own generator from LIGHT_PAYLOAD_SEED (20261007).
"""
import itertools

import numpy as np

BUDGET_SEED = 20261002
LIGHT_PAYLOAD_SEED = 20261007
POOL_PAYLOADS = (95, 180, 278)
BUDGET_RUNS = (2, 5, 10, 20)
STRATEGIES = ["random", "one_payload", "spread", "spread_step", "trajectory"]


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


def budget_draws(payload, mode):
    """Budget-curve draws as (strategy, number of runs K, runs).

    K = 1 enumerates every pool run once ("single", shared by all strategies). For each K in BUDGET_RUNS
    (2, 5, 10, 20), 30 distinct sets per strategy:
      random       K runs from the pool;
      one_payload  one payload at random, K of its runs;
      spread       payload counts as equal as possible (extra runs to random payloads);
      spread_step  spread over step runs only;
      trajectory   trajectory runs only (K = 2 enumerated, K = 5 drawn; no larger K).
    """
    rng = np.random.default_rng(BUDGET_SEED)
    pool = [i for i in range(len(payload)) if payload[i] != 148]
    by_payload = {M: [i for i in pool if payload[i] == M] for M in POOL_PAYLOADS}
    step_by_payload = {M: [i for i in by_payload[M] if mode[i] == "step"] for M in by_payload}
    trajectories = [i for i in pool if mode[i] == "trajectory"]
    draws = [("single", 1, (i,)) for i in pool]

    for strategy in STRATEGIES:
        for K in BUDGET_RUNS:
            if strategy == "trajectory" and K > 5:
                continue
            if strategy == "trajectory" and K == 2:
                draws += [(strategy, K, s) for s in itertools.combinations(trajectories, 2)]
                continue
            seen = set()
            while len(seen) < 30:
                if strategy == "random":
                    s = rng.choice(pool, K, replace=False)
                elif strategy == "one_payload":
                    s = rng.choice(by_payload[rng.choice(POOL_PAYLOADS)], K, replace=False)
                elif strategy == "spread":
                    s = spread_draw(rng, K, by_payload)
                elif strategy == "spread_step":
                    s = spread_draw(rng, K, step_by_payload)
                else:
                    s = rng.choice(trajectories, K, replace=False)
                key = tuple(sorted(int(v) for v in s))
                if key not in seen:
                    seen.add(key)
                    draws.append((strategy, K, key))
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


def ninety_minute_draws(payload, mode):
    """The 30 spread draws of 20 runs (7/7/6 over the pool payloads, about 90 min) as (draw index, runs)."""
    return [(d, runs) for d, (s, K, runs) in enumerate(budget_draws(payload, mode)) if s == "spread" and K == 20]


def light_payload_draws(payload):
    """30 distinct sets of 10 runs of the lightest pool payload (95 kg, 29 runs), as sorted tuples of run indices.
    The sets come from one pool and share runs."""
    rng = np.random.default_rng(LIGHT_PAYLOAD_SEED)
    light = np.flatnonzero(payload == min(POOL_PAYLOADS))
    draws = []
    while len(draws) < 30:
        key = tuple(sorted(int(i) for i in rng.choice(light, 10, replace=False)))
        if key not in draws:
            draws.append(key)
    return draws

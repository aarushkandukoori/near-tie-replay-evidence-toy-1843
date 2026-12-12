"""Token-level toy of a fixed-seed replay check, on synthetic data only.

Toy illustration on synthetic data. Inspired by Ortega-Fernandez et al.,
Anytime-valid detection of LLM weight exfiltration (arXiv:2610.11843).
Every number and rule below (vocabulary size, jitter level, response length,
attacker rules, margin split) is the toy's own choice. None of it is taken
from the paper, and nothing here is the paper's code or data.

One token position in the toy:
  * Random logits over a small vocabulary. Each response draws its own logit
    scale, so some responses are peaky and some are flat.
  * Gumbel-max sampling with offsets fixed by a committed seed. The trusted
    verifier replays exactly and gets the prescribed token y_star.
  * The serving side adds tiny benign jitter (NOISE_SD) to the leading
    perturbed logits, so a near-tie can flip and give an innocent mismatch.
  * Seed-aware toy attacker: knows the offsets. Where its seeded margin is
    below delta, the choice between its top two tokens carries one payload bit.
  * Seed-blind toy attacker: sees raw logits only. Where its raw top-two gap is
    below tau, it sends one of those two tokens according to the payload bit.
    Elsewhere it passes the normal sampled token through.
Each mismatch is tagged low or high by the verifier's own seeded margin
(prescribed perturbed logit minus served perturbed logit) against MARGIN_SPLIT.
Only the standard library is used.
"""

import math

VOCAB = 8                 # toy vocabulary size
TOKENS_PER_RESPONSE = 100  # toy response length
NOISE_SD = 0.01           # benign numerical jitter on logits (toy value)
N_JITTER = 3              # jitter is applied to the leading candidates only
SCALE_RANGE = (0.8, 3.0)  # per-response logit scale (sets entropy)
MARGIN_SPLIT = 0.05       # verifier margin that separates low and high mismatches


def _gumbel(rng):
    """One standard Gumbel draw from a seeded random.Random."""
    u = rng.random()
    while u <= 0.0:
        u = rng.random()
    return -math.log(-math.log(u))


def _kind(tok, y_star, pert):
    """Classify a served token. 0 = match, 1 = low margin mismatch, 2 = high."""
    if tok == y_star:
        return 0
    return 1 if pert[y_star] - pert[tok] < MARGIN_SPLIT else 2


def simulate_response(rng, deltas=(), taus=(), length=TOKENS_PER_RESPONSE):
    """Simulate one synthetic response and return mismatch tallies.

    Returns a dict with
      benign: (low, high) mismatch counts of the honest server,
      sa, sb: lists of (low, high) counts, one entry per delta or tau,
      sa_bits, sb_bits: payload bits embedded, one entry per delta or tau.
    All variants share the same token stream and payload bits, so the sweep
    compares settings on identical randomness.
    """
    scale = rng.uniform(*SCALE_RANGE)
    b_lo = 0
    b_hi = 0
    nd, nt = len(deltas), len(taus)
    sa_lo, sa_hi, sa_bits = [0] * nd, [0] * nd, [0] * nd
    sb_lo, sb_hi, sb_bits = [0] * nt, [0] * nt, [0] * nt
    idx = range(VOCAB)
    for _ in range(length):
        raw = [scale * rng.gauss(0.0, 1.0) for _ in idx]
        pert = [r + _gumbel(rng) for r in raw]
        order = sorted(idx, key=pert.__getitem__, reverse=True)
        y_star = order[0]
        # Serving side: tiny jitter, only relevant among the leading candidates.
        served = sorted(
            ((pert[i] + rng.gauss(0.0, NOISE_SD), i) for i in order[:N_JITTER]),
            reverse=True,
        )
        a1, a2 = served[0][1], served[1][1]
        margin = served[0][0] - served[1][0]  # attacker's own seeded margin
        k_honest = _kind(a1, y_star, pert)
        if k_honest == 1:
            b_lo += 1
        elif k_honest == 2:
            b_hi += 1
        bit = rng.random() < 0.5  # payload bit for this position

        if nd:
            k_alt = _kind(a2, y_star, pert)
            for j, d in enumerate(deltas):
                k = k_honest
                if margin < d:
                    sa_bits[j] += 1
                    if bit:
                        k = k_alt
                if k == 1:
                    sa_lo[j] += 1
                elif k == 2:
                    sa_hi[j] += 1

        if nt:
            r_order = sorted(idx, key=raw.__getitem__, reverse=True)
            r1, r2 = r_order[0], r_order[1]
            gap = raw[r1] - raw[r2]
            k_raw = _kind(r2 if bit else r1, y_star, pert)
            for j, t in enumerate(taus):
                k = k_honest
                if gap < t:
                    sb_bits[j] += 1
                    k = k_raw
                if k == 1:
                    sb_lo[j] += 1
                elif k == 2:
                    sb_hi[j] += 1

    return {
        "benign": (b_lo, b_hi),
        "sa": list(zip(sa_lo, sa_hi)),
        "sa_bits": sa_bits,
        "sb": list(zip(sb_lo, sb_hi)),
        "sb_bits": sb_bits,
    }

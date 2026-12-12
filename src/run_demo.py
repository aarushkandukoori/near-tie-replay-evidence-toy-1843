"""Toy demo entry point: near-tie hiding vs evidence per response.

Toy illustration on synthetic data only. Inspired by Ortega-Fernandez et al.,
Anytime-valid detection of LLM weight exfiltration (arXiv:2610.11843).

Steps:
  1. Simulate benign calibration responses and, with another fixed seed,
     monitored responses under a sweep of toy attacker settings.
  2. Summarize each response in two ways. Count only: the number of
     mismatches (capped at K_MAX). Margin split: low and high margin
     mismatch counts kept apart (capped at K_MAX and H_MAX).
  3. For each setting and summary, compute KL(attacked || benign) in nats.
     This is the expected log growth per response of an oracle
     likelihood-ratio e-value that knows the attacker exactly. It is only a
     yardstick for how much evidence a summary carries, not a detector.
  4. Convert it to approximate responses to reach e = 1/ALPHA, as
     ln(1/ALPHA)/KL, and to payload bits leaked by then.
The plug-in KL has a small positive bias. The benign vs benign value is
reported as a noise floor, and points near it should not be read closely.
Needs only the Python standard library. matplotlib is optional.
"""

import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from toy_sim import TOKENS_PER_RESPONSE, simulate_response  # noqa: E402
from plotting import save_figure  # noqa: E402

SEED_CAL = 1234
SEED_MON = 5678
N_CAL = 4000
N_MON = 4000
K_MAX = 4          # cap on low margin (or total) mismatch count
H_MAX = 2          # cap on high margin mismatch count
ALPHA = 0.01       # evidence target e = 1/ALPHA = 100
DELTAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
TAUS = [0.01, 0.03, 0.1, 0.3, 1.0]
REPORT_DELTAS = [0.01, 0.1]
REPORT_TAU = 0.1
RESP_CAP = 1e7


def hist_count(pairs):
    """Histogram of total mismatches per response, capped at K_MAX."""
    h = [0] * (K_MAX + 1)
    for lo, hi in pairs:
        h[min(lo + hi, K_MAX)] += 1
    return h


def hist_split(pairs):
    """Joint histogram of (low, high) margin mismatches per response."""
    h = [0] * ((K_MAX + 1) * (H_MAX + 1))
    for lo, hi in pairs:
        h[min(lo, K_MAX) * (H_MAX + 1) + min(hi, H_MAX)] += 1
    return h


def kl_smoothed(p_hist, q_hist):
    """KL(p || q) in nats between two histograms, add-half smoothed."""
    zp = sum(p_hist) + 0.5 * len(p_hist)
    zq = sum(q_hist) + 0.5 * len(q_hist)
    total = 0.0
    for a, b in zip(p_hist, q_hist):
        p = (a + 0.5) / zp
        q = (b + 0.5) / zq
        total += p * math.log(p / q)
    return total


def responses_to_evidence(kl):
    """Approximate responses for the oracle e-value to reach 1/ALPHA."""
    if kl <= 0.0:
        return RESP_CAP
    return min(RESP_CAP, max(1.0, math.log(1.0 / ALPHA) / kl))


def sweep(mon, key, grid, p0_count, p0_split):
    """Evidence and capacity numbers for every setting of one toy attacker."""
    rows = []
    n = len(mon)
    for k, value in enumerate(grid):
        pairs = [m[key][k] for m in mon]
        bits = sum(m[key + "_bits"][k] for m in mon) / n
        kl_c = kl_smoothed(hist_count(pairs), p0_count)
        kl_s = kl_smoothed(hist_split(pairs), p0_split)
        rows.append({
            "value": value,
            "bits": bits,
            "mism": sum(lo + hi for lo, hi in pairs) / n,
            "resp_count": responses_to_evidence(kl_c),
            "resp_split": responses_to_evidence(kl_s),
        })
    return rows


def series_from(rows, label, summary, style, prefix, annotate):
    """Pack one curve for the figure."""
    rkey = "resp_" + summary
    return {
        "label": label, "style": style, "annotate": annotate,
        "x": [r["bits"] for r in rows],
        "resp": [r[rkey] for r in rows],
        "leak": [r["bits"] * r[rkey] for r in rows],
        "tags": [f"{prefix}={r['value']:g}" for r in rows],
    }


def sig(x):
    """Round to 4 significant digits for the JSON file."""
    return float(f"{x:.4g}")


def pick(rows, value):
    """Row of a sweep with the given parameter value."""
    for r in rows:
        if abs(r["value"] - value) < 1e-12:
            return r
    raise ValueError(f"value {value} not in sweep")


def main():
    t0 = time.time()
    out_dir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(out_dir, exist_ok=True)

    rng_cal = random.Random(SEED_CAL)
    cal = [simulate_response(rng_cal)["benign"] for _ in range(N_CAL)]
    p0_count, p0_split = hist_count(cal), hist_split(cal)

    rng_mon = random.Random(SEED_MON)
    mon = [simulate_response(rng_mon, DELTAS, TAUS) for _ in range(N_MON)]
    mon_benign = [m["benign"] for m in mon]
    floor_count = kl_smoothed(hist_count(mon_benign), p0_count)
    floor_split = kl_smoothed(hist_split(mon_benign), p0_split)

    sa = sweep(mon, "sa", DELTAS, p0_count, p0_split)
    sb = sweep(mon, "sb", TAUS, p0_count, p0_split)

    n_mm = sum(lo + hi for lo, hi in cal)
    n_hi = sum(hi for _, hi in cal)
    benign_rate = n_mm / (N_CAL * TOKENS_PER_RESPONSE)

    print("Toy illustration on synthetic data (fixed seeds).")
    print(f"benign: token mismatch rate {benign_rate:.4f}, "
          f"mismatches per response {n_mm / N_CAL:.3f}, "
          f"share with high verifier margin {n_hi / max(n_mm, 1):.4f}")
    print(f"noise floor KL in nats: count only {floor_count:.5f}, "
          f"margin split {floor_split:.5f}")
    print(f"approx responses to reach e = {1 / ALPHA:g} (oracle yardstick):")
    print(f"{'attacker':<11}{'setting':>10}{'bits/resp':>11}{'mism/resp':>11}"
          f"{'split':>12}{'count only':>12}")
    for name, rows, p in (("seed-aware", sa, "delta"), ("seed-blind", sb, "tau")):
        for r in rows:
            print(f"{name:<11}{p + '=' + format(r['value'], 'g'):>10}"
                  f"{r['bits']:>11.3f}{r['mism']:>11.3f}"
                  f"{r['resp_split']:>12.4g}{r['resp_count']:>12.4g}")

    results = {"benign_token_mm_rate": sig(benign_rate),
               "null_kl_split": sig(floor_split)}
    for d in REPORT_DELTAS:
        r, tag = pick(sa, d), f"sa_d{d:g}"
        results[tag + "_bits"] = sig(r["bits"])
        results[tag + "_resp_split"] = sig(r["resp_split"])
        results[tag + "_resp_count"] = sig(r["resp_count"])
    r, tag = pick(sb, REPORT_TAU), f"sb_t{REPORT_TAU:g}"
    results[tag + "_bits"] = sig(r["bits"])
    results[tag + "_resp_split"] = sig(r["resp_split"])
    results[tag + "_resp_count"] = sig(r["resp_count"])
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    series = [
        series_from(sa, "seed-aware attacker, margin split", "split", "sa_split", "d", True),
        series_from(sa, "seed-aware attacker, count only", "count", "sa_count", "d", False),
        series_from(sb, "seed-blind attacker, margin split", "split", "sb_split", "t", True),
        series_from(sb, "seed-blind attacker, count only", "count", "sb_count", "t", False),
    ]
    floor_resp = responses_to_evidence(max(floor_count, floor_split))
    title = "Toy on synthetic data: near-tie hiding vs evidence per response"
    renderer = save_figure(os.path.join(out_dir, "figure.png"), series, floor_resp, title)

    print(f"wrote results/results.json and results/figure.png ({renderer}) "
          f"in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()

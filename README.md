# Near-tie hiding versus replay evidence in a toy sampler

On synthetic Gumbel-max sampling with tiny benign logit jitter, the demo sweeps how tightly a toy attacker confines payload bits to near-ties and plots payload bits per response against an oracle estimate of how many responses a mismatch summary needs to build strong evidence.

Inspired by Ortega-Fernandez et al., Anytime-valid detection of LLM weight exfiltration (arXiv:2610.11843). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/near-tie-replay-evidence-toy-1843/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Benign token mismatch rate (share of tokens) | 0.003397 |
| Benign vs benign noise floor, margin split (nats) | 0.0003602 |
| Seed-aware, delta 0.01: payload bits per response | 0.6002 |
| Seed-aware, delta 0.01: responses to e = 100 (split) | 609.3 |
| Seed-aware, delta 0.01: responses to e = 100 (count) | 608.5 |
| Seed-aware, delta 0.1: payload bits per response | 5.883 |
| Seed-aware, delta 0.1: responses to e = 100 (split) | 1.0 |
| Seed-aware, delta 0.1: responses to e = 100 (count) | 1.447 |
| Seed-blind, tau 0.1: payload bits per response | 8.269 |
| Seed-blind, tau 0.1: responses to e = 100 (split) | 1.0 |
| Seed-blind, tau 0.1: responses to e = 100 (count) | 1.0 |

- In this toy run, benign responses had a token mismatch rate of 0.0034 (0.340 mismatches per response), and none of those mismatches had a high verifier margin (0.0000).
- The seed-aware toy attacker at delta=0.01 carried 0.600 payload bits per response, and the oracle yardstick needed about 609.3 responses (margin split) or 608.5 (count only) to reach e = 100.
- Loosening the seed-aware attacker raised its payload and shortened the evidence trail. At delta=0.1 it carried 5.883 bits per response, and the margin split reached e = 100 in about 1 response versus 1.447 for count only.
- The seed-blind toy attacker was much easier to separate once the margin was used. At tau=0.01 it carried 0.853 bits per response, and the split needed about 1.761 responses versus 13.37 for count only.
- The benign versus benign noise floor was small, at 0.00036 nats for both the count only and margin split summaries.

## Limits

- This is a toy illustration on synthetic data the code generates (an 8-token vocabulary, Gumbel-max sampling, fixed seeds), not the paper's data or setting.
- The responses-to-e = 100 figures come from an oracle likelihood-ratio yardstick based on KL divergence, so they are approximate and are not a test of any practical detector or of the paper's method.
- Only one fixed-seed run was made, so there are no error bars and the small gaps (such as 609.3 versus 608.5) may not be meaningful.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu

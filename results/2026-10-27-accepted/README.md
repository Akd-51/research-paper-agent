# Accepted run — 2026-10-27

First run the skeptic accepted. Reproduction target: *Grokking: Generalization
Beyond Overfitting on Small Algorithmic Datasets* (Power et al., 2022).

**Verdict:** accepted in round 1. The phenomenon reproduced across 3 seeds; the
paper's "~10k steps" figure turned out to depend on the training fraction,
which the headline claim does not mention.

| train fraction | steps until test acc > 99% | seeds |
|---|---|---|
| 50% | 1,800 | 1 |
| 30% | 4,000 / 4,800 / 5,000 | 3 |
| 25% | 7,600 | 1 |
| 20% | 9,600 / 14,400 / 20,800 | 3 |

Settings matched Appendix A.1 exactly: 2 layers, width 128, 4 heads, 396,800
non-embedding params, AdamW, lr 1e-3, weight decay 1, betas (0.9, 0.98),
10-step linear warmup, batch 512.

## Files

| file | what it is |
|---|---|
| `report.json` | what `run.py` wrote: final claim, verdict, skeptic note, full ledger |
| `hypotheses.json` | the H1 belief with confidence and evidence |
| `provenance.json` | all 11 runs, each with its full labelled curve and code hash |
| `experiments/` | the four scripts the builder wrote, as it wrote them |
| `run.log` | the complete run, every builder step and all four skeptic rounds |
| `report.html` | source of the published write-up |

Published write-up: <https://claude.ai/artifact/7VPpPVfoFgAvb8cHozdq7S> (private)

## Two things in here worth not losing

**The builder caught a data leak in its own code.** An early script put the
answer token `c` inside the input and read the prediction from that same
position; causal attention let the model copy it through, giving 100% held-out
accuracy by step 200. It diagnosed the mechanism, fixed the tokenization to
`[a, op, b, =]`, and left the bad run in `provenance.json` flagged rather than
deleting it. That run is the `jump=200` row.

**A critique made without evidence sent the work backwards.** An earlier round
rejected the run for using batch size 512 "rather than the paper's full-batch
regime", and the builder complied — away from the paper. Appendix A.1 says 512.
The reviewer could not check because it could not read the appendix.

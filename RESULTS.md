# Results — Reproducing "Grokking"

**Paper:** Power et al., *Grokking: Generalization Beyond Overfitting on Small
Algorithmic Datasets* (2022), [arXiv:2201.02177](https://arxiv.org/abs/2201.02177).

**Task reproduced:** modular addition, `(a + b) mod 97`, learned by a small
2-layer transformer — the paper's cleanest grokking setup.

All numbers below come from real runs logged in
[`results/2026-10-27-accepted/provenance.json`](results/2026-10-27-accepted/provenance.json).
Every run trained on a CUDA GPU (`device: cuda`) for 20,000 steps with
`weight_decay: 1.0`, `lr: 0.001`, AdamW.

---

## What the paper claims

- **Headline:** on a small, clean math task a network **memorizes first and
  generalizes much later** — training accuracy saturates early while held-out
  (test) accuracy stays near zero, then *suddenly* jumps to near-perfect long
  after training looks "done." This late snap is called **grokking**.
- **Less data → later grok:** the smaller the fraction of equations shown
  during training, the more steps it takes before the generalization jump.
- **Regularization matters:** weight decay is a key ingredient that pushes the
  model off the memorized solution and onto the real rule.

---

## What this project verified

| Paper claim | Evidence from our runs | Verified |
|---|---|---|
| Memorize early, generalize late | `grok_frac` seed 0: train = 1.0 at **step 400**, test still < 0.16 until step 3000, then → 0.9997 by **step 5000** | ✅ |
| The jump is abrupt | test rose 0.26 → 0.44 → 0.78 → 0.97 → 0.9997 across steps 3400–5000 | ✅ |
| Less data → later grok | 50% train data: grok at **step 1800**. 30% train data: grok at **step 4800–5000** | ✅ (2 points) |
| Not luck | `grok_frac` grokked on **seed 0 and seed 1** (jump at 5000 and 4800) | ✅ |

### The textbook curve — `grok_frac.py`, seed 0 (30% train data, jump at step 5000)

| step | train_acc | test_acc | phase |
|---|---|---|---|
| 200 | 0.88 | 0.003 | flailing |
| **400** | **1.00** | 0.019 | **memorized** (train perfect, test ~0) |
| 1000 | 1.00 | 0.040 | flat gap |
| 2000 | 1.00 | 0.077 | flat gap |
| 3000 | 1.00 | 0.159 | flat gap |
| 3400 | 1.00 | 0.260 | stirring |
| 4000 | 1.00 | 0.443 | climbing |
| 4400 | 1.00 | 0.782 | snapping |
| **5000** | **1.00** | **0.9997** | **grokked** |
| 20000 | 1.00 | ~1.00 | locked in |

Train hits 100% at step 400; the model does not generalize until ~5000 — a
~4,600-step gap of "looks stuck, isn't." That gap *is* the paper's result.

### Less data takes longer (the paper's trend, in our data)

| train fraction | script | grok step |
|---|---|---|
| 50% | `grok_add.py` | ~1800 |
| 30% | `grok_frac.py` | ~4800–5000 |

Fewer training examples → later jump, matching the paper's direction.

---

## Bonus: the skeptic caught a fake

The paper's result is `final_test_accuracy = 1.0`. So is a **data leak**, where
the answer is accidentally reachable from the input and the model just copies it
— it also scores 1.0. The number alone cannot tell them apart; only the *shape*
of the learning curve can.

Our **first** `grok_add.py` run (`code_version: 2fabd32ae9d1`) showed test = 1.0
**from the very first measurement (step 200)** — perfect generalization with no
memorization gap. That is the fingerprint of a leak, not of grokking.

- The leak audit + the skeptic's checklist item 3 ("held-out accuracy that
  arrives before or alongside train accuracy means the answer was reachable from
  the input") flagged it.
- The builder rewrote the script (`code_version: a20febd0d7ed`); the honest
  rerun started at test = 0.0087 and grokked at **step 1800**.

Same final number (1.0) in both — but one was copied and one was learned. The
adversarial second agent exists precisely to tell those apart.

---

## What this project did *not* verify (scope / honesty)

- **Weight decay was used, not ablated.** We confirmed grokking happens *with*
  `weight_decay = 1.0`; we did not run a `weight_decay = 0` control to prove it
  is *necessary*. That ablation is the natural next experiment.
- **Only two data fractions (0.5, 0.3).** Two points agree with the paper's
  trend; they are not the full grok-time-vs-data-fraction curve the paper plots.
- **One operation.** Modular addition only; the paper covers several modular
  operations.
- **Few seeds.** Enough to rule out pure luck, not enough for error bars.

---

## One-paragraph summary

The paper claims networks on small modular-arithmetic tasks **memorize early and
generalize much later** ("grokking"), with the delay growing as training data
shrinks. This two-agent system reproduced that directly: a transformer memorized
the training set by step 400 but only generalized to held-out data at step 1,800
(50% data) and step 5,000 (30% data) — confirming both the delayed snap and the
"less data → later grok" trend across seeds. The adversarial skeptic additionally
caught a data-leak bug that produced a *fake* instant grok, forcing a corrected
rerun — demonstrating the system verifies **genuine** reproductions, not just
high accuracy numbers.

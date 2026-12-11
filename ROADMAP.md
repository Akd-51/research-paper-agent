# Roadmap — toward a general paper-verification agent

This project reproduces **one** paper's central result end-to-end (see
[RESULTS.md](RESULTS.md)). This file is the honest answer to *"could it verify
**any** paper?"* and the path from here to a much broader verifier.

---
  
## Can an agent verify *any* research paper?

**Fully, autonomously — no.** Some papers can't be reproduced by any agent,
regardless of how good it is:

- **Compute cost** — GPT-scale results cost millions in GPUs to rerun.
- **Private data** — clinical, proprietary, or internal datasets can't be obtained.
- **The physical world** — wet-lab biology, physics apparatus, human-subject
  studies need a lab, not code.
- **Pure theory** — verifying a *proof* is formal theorem-proving, a different
  problem from reproduction.
- **Underspecified papers** — if the recipe isn't in the paper, even human
  experts can't reproduce it (the real reproducibility crisis).

So the realistic goal is not "reproduce everything."

## The reframe: four honest verdicts

Instead of one impossible target, the agent produces the **strongest honest
verdict the available resources allow**, one of:

1. **Fully reproduced** — ran it, numbers match.
2. **Reproduced at reduced scale** — ran a smaller version; trend matches, caveat stated.
3. **Plausibility assessment** — can't run it, but checks the logic, math, and
   claimed numbers against known baselines.
4. **Out of scope** — and says *why* (compute / data / physical / theory).

A **router** that classifies each paper and picks the right lane is the core of
a general system.

---

## Phases (each builds on the last)

### Phase 0 — current ✅
One paper (grokking), one result, with the three hard parts already in place:
- **hypothesis ledger** (`hypotheses.json`),
- **experiment provenance** — code version + seed → number (`provenance.json`),
- **adversarial skeptic** that must be satisfied before a claim is reported.

### Phase 1 — generalize the verifier *(highest value / least new code)*
Teach the skeptic result-types beyond held-out accuracy:
- regression error (MSE), "faster convergence", A/B comparisons.
- more datasets (MNIST) and more operations (modular sub/mul/div).
Reuses nearly all existing machinery. See [CANDIDATE_PAPERS.md](CANDIDATE_PAPERS.md)
if present for target papers.

### Phase 2 — robust paper ingestion
`read_paper` currently reads text only. Add:
- a **vision model** to read figures and tables (where key numbers often live),
- **reference / linked-code following** (read the paper's GitHub repo),
- **web search** to fill details the PDF omits.
This is what turns "works on a clean PDF" into "works on real papers."

### Phase 3 — compute scaling & orchestration
- **checkpoint + resume** for long runs (the "days-long runs" capability),
- a **compute-budget manager**, optional **cloud GPUs**,
- when full scale is infeasible, run a **reduced-scale** version and label the
  result as verdict #2 rather than overclaiming.

### Phase 4 — divergence analysis *(the hard research-lifecycle part)*
Move from "match / no match" to *"we got 0.94, paper says 0.97 — likely because
of X"* (seed, a missing detail, a different split). This is the exact weakness
current agents are documented to have, and the most valuable piece.

### Phase 5 — breadth & triage
Build the **router**: classify each paper into one of the four verdict lanes and
route it. Now the agent can be pointed at *any* paper and return an honest
verdict instead of failing or faking one.

---

## Bottom line

- "Verify any paper fully" → **no** (hard walls: compute, data, physics, theory).
- "Give any paper an honest, well-reasoned verdict" → **yes**, and it's a real
  research direction.
- This repo is a complete **Phase 0**. Phases 1–2 hold the biggest achievable
  gains for a solo builder.

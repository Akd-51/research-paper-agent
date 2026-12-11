# Decisions log

Every code-change decision on this project, with the reasoning — so the *why* is
never lost. No silent decisions (see [CLAUDE.md](CLAUDE.md)).

**Entry format:**

```
## <date> — <short title>
- Changed:  <file / code that changed>
- Decision: <what was chosen>
- Why:      <reasoning: library vs alternatives, pattern, tradeoff, approach>
- Rejected: <what we did NOT do, and why>
```

---

## Backfilled — key decisions already in the codebase

These were made in earlier sessions; recorded here so the log is complete.

### Memory is plain JSON files, not a database
- Changed: `ledger.py` (`hypotheses.json`, `provenance.json`)
- Decision: store all agent state as JSON files on disk.
- Why: a run must survive a crash and resume; JSON is human-readable, zero-setup,
  and enough at this scale.
- Rejected: SQLite/Postgres — real overhead and schema work for data this small.
  (Would revisit at larger scale.)

### Experiments run as a separate subprocess
- Changed: `research_tools.py` `run_experiment` (`subprocess.run` + timeout)
- Decision: run model-written scripts in their own OS process with a timeout.
- Why: generated code can crash, hang, or blow up memory — a separate process
  means it dies on its own without taking the agent down (crash isolation).
- Rejected: running the code in-process (one bad script kills the whole run);
  full Docker sandboxing (heavier than needed locally — noted as a real need
  before running untrusted code anywhere that matters).

### Two brains behind one interface (builder + skeptic)
- Changed: `brain.py`, `skeptic.py`, `run.py`
- Decision: a builder LLM that acts, and a separate adversarial skeptic LLM that
  must approve a claim before it is reported.
- Why: a single AI marking its own homework waves through its own mistakes; an
  adversary catches them (it caught a real data leak).
- Rejected: one agent self-reporting success.

### Skeptic `max_tokens` raised to 5000
- Changed: `skeptic.py` `make_openrouter_skeptic_brain`
- Decision: give the skeptic a large token budget.
- Why: DeepSeek is a reasoning model — hidden reasoning tokens count against
  `max_tokens`. At 400 the visible JSON verdict got truncated and failed to
  parse, which fails safe to REJECT and sent the builder back for no reason.
- Rejected: a tight budget — it silently broke the verdict.

---

## Session decisions

### 2026-11-01 — Added project governance docs
- Changed: created `CLAUDE.md`, `Decisions.md`, `flow.md` (no code behavior changed)
- Decision: encode the working rules in `CLAUDE.md` and keep a decision log + an
  execution-flow map as living docs.
- Why: so the *why* behind changes and the *how* of execution are always written
  down, and I learn by having both explained — not just handed working code.
- Rejected: keeping rules only in chat (lost between sessions).

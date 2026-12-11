# Execution flow

How execution actually travels through the code. Kept current as we change things
(see [CLAUDE.md](CLAUDE.md)).

## Entry point

`python run.py` → `main()` in [run.py](run.py).

## Execution order (one full run)

1. **(module load, top of `run.py`)** reconfigure stdout/stderr to UTF-8; then
   `load_dotenv()` loads `OPENROUTER_API_KEY` from `.env` into the environment.
2. `main()` parses argv → workspace dir + `--smoke` flag.
3. `Ledger(workspace)` — loads or creates `hypotheses.json` + `provenance.json`.
4. `ResearchTools(workspace, ledger, paper_path="papers/grokking.pdf")`.
5. `pick_builder_brain()` → OpenRouter (DeepSeek) / Gemini / mock, by which key is set.
6. `pick_skeptic_brain()` → OpenRouter / mock.
7. build the `task` string (adds smoke-test instructions if `--smoke`).
8. `claim = run_agent(builder, tools, task)` — the builder investigates (below).
9. **the gate loop** (rounds 1..`MAX_ROUNDS`=4):
   `verdict = review_claim(skeptic, claim, ledger)`
   → if `accepted`: break
   → else: `claim = run_agent(builder, tools, task + skeptic critique)` and loop.
10. `write_report(workspace, ledger, claim, verdict)` → `workspace/report.json`.

## The builder loop — `run_agent()` in [agent.py](agent.py)

Repeats up to `max_steps`=30, one step = one LLM call:

1. **THINK** — `brain(BUILDER_SYSTEM, TOOL_SCHEMAS, messages)`.
2. if `stop_reason != "tool_use"` → return the response text as the **claim**.
3. **ACT** — for each `tool_use` block: `dispatch(tools, name, input)`.
4. **OBSERVE** — append each result as a `tool_result` to `messages`; back to step 1.

## What calls what (call graph)

```
run.py : main()
 ├─ Ledger()                         ledger.py
 ├─ ResearchTools()                  research_tools.py
 ├─ pick_builder_brain()  ─────────► brain.make_openrouter_builder_brain()   brain.py
 ├─ pick_skeptic_brain()  ─────────► skeptic.make_openrouter_skeptic_brain() skeptic.py
 ├─ run_agent(builder, tools, task)  agent.py
 │    ├─ brain(system, schemas, messages) ──► OpenRouter API      brain.py
 │    └─ dispatch(tools, name, input)                             registry.py
 │         ├─ tools.read_paper()        ──► pypdf, _slice_section res._tools.py
 │         ├─ tools.write_code()        ──► writes workspace/experiments/*.py
 │         ├─ tools.run_experiment()    ──► subprocess.run(script, seed)
 │         │      ├─ _parse_result_line()   (reads RESULT {...})
 │         │      ├─ _leakage_audit()       (leak check on the curve)
 │         │      └─ ledger.log_provenance()                      ledger.py
 │         └─ tools.update_ledger()     ──► ledger.set_hypothesis() ledger.py
 ├─ review_claim(skeptic, claim, ledger)                          skeptic.py
 │    └─ skeptic_brain(claim, ledger)
 │         ├─ _build_review_prompt(claim, ledger)
 │         │      └─ ledger.summary()  (hypotheses + real per-seed results)
 │         ├─ OpenRouter API
 │         └─ _parse_verdict()  (JSON → {accepted, critique}; fail-safe REJECT)
 └─ write_report() ──► ledger.summary() ──► workspace/report.json
```

## Changed this session

- 2026-11-01: none (code behavior unchanged — only added `CLAUDE.md`,
  `Decisions.md`, and this file).

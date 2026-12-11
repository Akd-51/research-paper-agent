# Architecture — agents, tools, and the JSON that flows between them

A full walkthrough of **every prompt**, **every tool's JSON in/out**, and **how
the data is received and used**. The diagram of this lives in the chat that
produced this file; the text below is the authoritative version.

---

## 0. The shape of the whole system

```
User task
   │
   ▼
Orchestrator (run.py) ──────────────── drives the loop, max 4 rounds
   │
   ▼
Builder agent (agent.py + brain.py)      "think → act → observe"
   │   picks a tool each turn, via the dispatch() allow-list gate
   ▼
Tools (research_tools.py)
   read_paper · write_code · run_experiment · update_ledger
   │   every tool returns a dict (JSON); run_experiment also runs a leak audit
   ▼
Memory (ledger.py)  →  hypotheses.json  +  provenance.json
   │
   ▼
Skeptic agent (skeptic.py)   reads the memory, runs a 5-point checklist
   │
   ├── REJECT → critique goes back to the builder → loop
   └── ACCEPT → Report (report.json)
```

Two LLM "brains" (builder, skeptic), four tools, two JSON memory files, one
orchestrator loop. Nothing important lives in an LLM's head — all state is in
the JSON files, so a run can crash and resume.

---

## 1. The two agent prompts

### 1a. Builder system prompt — `agent.py` `BUILDER_SYSTEM`

> You are a careful ML-reproduction engineer. You investigate a paper ONLY
> through the provided tools — never invent numbers.
>
> Work step by step: read the paper, write an experiment, run it (with SEVERAL
> seeds, not one), then record a belief in the ledger with an honest confidence.
> A single run is never enough evidence. When you state a claim, say how
> confident you are and why. If your numbers differ from the paper's, say so and
> explain the likely reason instead of pretending they match.
>
> Every experiment script you write MUST read its seed from sys.argv[1] and print
> its metrics on one line, e.g.:
>   RESULT {"final_test_accuracy": 0.98, "jump_step": 9600, "settings": {"lr": 0.001}}
> run_experiment reads that line — no RESULT line means no result.

**Why each part is there:**

| Line | Job it does |
|---|---|
| "ONLY through the provided tools — never invent numbers" | stops the LLM hallucinating results it never ran; forces evidence |
| "SEVERAL seeds, not one" | one run can be luck; the skeptic will reject a 1-seed claim anyway |
| "record a belief … with an honest confidence" | makes the agent maintain the hypothesis ledger, not just chat |
| "if your numbers differ … explain the likely reason" | the divergence-reporting the research lifecycle needs |
| the `RESULT {...}` contract | the **machine-readable handshake** between the script and `run_experiment`; without it, a run produces no parseable number |

### 1b. Skeptic system prompt — `skeptic.py` `SKEPTIC_SYSTEM`

> You are a harsh, fair ML reviewer. Given a reproduction claim and its evidence,
> find the strongest reason it is NOT yet trustworthy. Check:
>   1. Enough seeds? One run can be luck — demand >= 3 unless told otherwise.
>   2. Right metric? Test/validation accuracy, not training accuracy.
>   3. No data leakage. Every run carries a `leakage_warnings` list … read it …
>      honest learning fits TRAIN first and generalizes much later …
>   4. Trained long enough? Grokking-style jumps appear late.
>   5. Settings match the paper (lr, weight decay, steps)?
> If every check passes, ACCEPT. Otherwise REJECT with one concrete next action.
> Reply with ONLY a JSON object: {"accepted": true|false, "critique": "<text>"}.

**Why each check exists:**

| Check | What it defends against |
|---|---|
| 1. seeds ≥ 3 | a lucky single run |
| 2. right metric | claiming success from *train* accuracy (memorization) |
| 3. no leakage | the answer leaking into the input → fake perfect score |
| 4. trained long enough | stopping during grokking's flat phase and declaring failure |
| 5. settings match | reproducing with the *wrong* recipe (not really the paper's result) |

The last line (`Reply with ONLY a JSON object`) is critical: the orchestrator
parses the reply as JSON, so free-form prose would break it.

**Note — two brains, one shape.** Both agents use the same brain signature
`brain(system, tool_schemas, messages) -> response`. The *builder* gets tools;
the *skeptic* gets none (it only reads evidence and returns a verdict).

---

## 2. The tool prompts and their JSON (the builder's hands)

The builder never sees the Python. It sees only **`TOOL_SCHEMAS`** in
`registry.py` — a menu of names + descriptions + input shapes. `dispatch()` is
the gate: a tool not on the menu is refused, and any exception becomes
`{"error": ...}` so one bad call never kills the loop.

For each tool: the **input** JSON the builder sends, and the **output** JSON it
gets back.

### 2a. `read_paper` — the eyes

- **Prompt (gist):** read the paper PDF; `section` is a heading/keyword, `offset`
  jumps to a character position (wins over `section`). One call does NOT show the
  whole paper — use `next_offset` / `keyword_hits` to navigate.
- **Input:** `{"section": "method"}` or `{"offset": 14000, "max_chars": 6000}`
- **Output:**
  ```json
  {
    "section": "method",
    "source": "grokking.pdf",
    "paper_chars": 29344,
    "offset": 0,
    "returned": 6000,
    "text": "...the actual paper text...",
    "next_offset": 6000,
    "keyword_hits": [812, 14903, 22104]
  }
  ```
- **How it's used:** the `text` goes into the builder's context so it can learn
  the recipe. `next_offset` / `keyword_hits` let it page through a long paper
  (one call only returns a window). Falls back to a canned recipe if no PDF.

### 2b. `write_code` — the pen

- **Prompt:** save a Python experiment script into the workspace.
- **Input:** `{"filename": "grok_add.py", "code": "import sys, torch\n..."}`
- **Output:** `{"wrote": "grok_add.py", "bytes": 5364}`
- **How it's used:** confirmation only. The script lands in
  `workspace/experiments/` and is later named by `run_experiment`.

### 2c. `run_experiment` — the hands (the only expensive tool)

- **Prompt (gist):** run a saved script with a seed; it MUST read the seed from
  `sys.argv[1]` and print `RESULT {...}` with a numeric held-out
  `final_test_accuracy`, an integer `steps`, and a named-key `curve`. Every
  result is audited for an answer leak.
- **Input:** `{"filename": "grok_add.py", "seed": 0}`
- **What happens inside (the important part):**
  1. hashes the script → `code_version` (pins exactly which code made the number)
  2. runs it as a **separate subprocess** with a timeout (a crash/hang can't take
     the agent down)
  3. parses the **last** `RESULT {...}` line into `metrics`
  4. **rejects** the run if `final_test_accuracy` isn't numeric, if `curve` isn't
     a list of objects with named keys, or if `settings.steps` isn't an integer
  5. runs `_leakage_audit(curve, settings)` → a list of plain-language warnings
  6. logs everything to provenance (see §3)
- **Output (success):**
  ```json
  {
    "result_id": "grok_add.py:seed0",
    "seed": 0,
    "elapsed_s": 214.1,
    "code_version": "a20febd0d7ed",
    "final_test_accuracy": 1.0,
    "jump_step": 1800,
    "curve": [{"step": 200, "train_acc": 0.38, "test_acc": 0.0087}, ...],
    "settings": {"steps": 20000, "lr": 0.001, "weight_decay": 1.0, ...},
    "leakage_warnings": []
  }
  ```
- **Output (rejected / leak):** an `{"error": ...}` dict, or a success dict with a
  non-empty `leakage_warnings` plus an `ACTION_REQUIRED` field telling the builder
  the number is not trustworthy yet.
- **How it's used:** the builder reads the number and the warnings; the **same
  warnings are written to provenance** so the skeptic judges the exact evidence
  the builder was handed (no "trust me").

### 2d. `update_ledger` — the memory writer

- **Prompt:** record/update a belief: claim, confidence (none/low/medium/high),
  status (untested/testing/reproduced/failed), evidence.
- **Input:**
  ```json
  {"hypothesis_id": "H1", "claim": "test acc jumps to ~99% near step 10k",
   "confidence": "high", "status": "reproduced",
   "evidence": ["seeds 0,1 grok at 1800-5000"]}
  ```
- **Output:** `{"hypothesis_id": "H1", "now": { ...the stored belief... }}`
- **How it's used:** writes into `hypotheses.json`. This is the belief the
  skeptic later interrogates.

---

## 3. The memory — `ledger.py` (two JSON files)

The ledger is plain JSON on disk, so the run survives crashes.

- **`hypotheses.json`** — what the agent currently believes (claim, confidence,
  status, evidence), written by `update_ledger`.
- **`provenance.json`** — one stamped row per number, written by
  `run_experiment`. Each row records: `result_id`, `value`, `code_version`
  (the script hash), `seed`, full `settings`, the full `reported` metrics
  (including `leakage_warnings` and the `curve`), and a `runs` counter.

**Why the stamping matters:** re-running the *same* code on the *same* seed is a
*reproducibility check*, not a new data point — so the ledger **folds a repeat
into the existing row** (`runs` += 1) instead of padding the evidence, and flags
it `nondeterministic` if the value changed under identical code+seed.

**What the skeptic reads:** `ledger.summary()` returns
`{hypotheses, provenance_count, seeds_seen, results}`, where `results()` is the
real per-seed numbers (value, code_version, settings, runs). This is the fix for
the old "evidence gap" — the skeptic now judges the **actual logged numbers**,
not just a count.

---

## 4. How the data moves (the loop in detail)

### 4a. Inside the builder — `run_agent` in `agent.py`

One turn of the loop:

1. **THINK** — `brain(BUILDER_SYSTEM, TOOL_SCHEMAS, messages)` → a response with
   `.stop_reason` and `.content` (text + `tool_use` blocks).
2. If `stop_reason != "tool_use"` → the builder is done; its text is the claim.
3. **ACT** — for each `tool_use` block: `dispatch(tools, name, input)` runs the
   tool and returns a dict.
4. **OBSERVE** — each result is wrapped as a `tool_result` and appended to
   `messages`:
   ```json
   {"type": "tool_result", "tool_use_id": "t3",
    "name": "run_experiment", "content": "{...the tool's JSON as a string...}"}
   ```
   The loop then goes back to step 1 with the tool output now in context.

So the tool's JSON output becomes the **next input** the brain sees — that's how
"observe" feeds the next "think."

### 4b. The gate — `run.py` main loop

```
claim = run_agent(builder, tools, task)          # builder proposes
for round in 1..4:
    verdict = review_claim(skeptic, claim, ledger)   # skeptic doubts
    if verdict.accepted: break
    claim = run_agent(builder, tools,                # builder answers the critique
                      task + "Skeptic rejected: " + verdict.critique)
write_report(workspace, ledger, claim, verdict)
```

The skeptic's `critique` is **fed back into the builder's next task** — that's
the reject loop in the diagram. The builder gathers more evidence (more seeds,
fixes the leak) and restates the claim.

### 4c. The skeptic's turn — `skeptic.py`

1. `_build_review_prompt(claim, ledger)` assembles: the claim, the hypotheses
   (self-report), the **LOGGED RESULTS** (real per-seed numbers), and the
   evidence counts.
2. The skeptic brain (an LLM, or the mock seed-count rule) runs the checklist.
3. `_parse_verdict(text)` extracts `{"accepted": bool, "critique": str}`. If the
   reply can't be parsed, it **fails safe → REJECT** (a garbled reply never
   passes a claim).

### 4d. The final artifact — `report.json`

```json
{
  "final_claim": "...the builder's last claim...",
  "accepted_by_skeptic": true,
  "skeptic_note": "...the critique or the acceptance note...",
  "ledger": { "hypotheses": {...}, "provenance_count": N,
              "seeds_seen": [...], "results": [...] }
}
```

This bundles the claim, the verdict, and the full evidence trail into one file a
human (or a reviewer) can audit.

---

## 5. The one thing to remember

Every arrow in the system is a **JSON dict**. A tool returns a dict → the loop
turns it into a `tool_result` string → the brain reads it as its next
observation. Numbers are stamped into provenance with the exact code+seed that
made them → the skeptic reads those stamped numbers → the verdict and the whole
trail land in `report.json`. No step trusts the step before it on its word; it
trusts the **logged data**. That discipline — evidence over self-report — is the
entire point of the project.

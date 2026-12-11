# paper-agent — a paper-replication research agent

Give it a recent ML paper that claims a result (say *"99% accuracy"*). The agent
tries to **reproduce that result from scratch** — it reads the paper, writes and
runs experiments, tracks what it believes, and reports where its numbers match
the paper and where they don't (and why).

The twist that makes this more than a coding bot: a **skeptic agent** whose only
job is to attack the main agent's claims *before* they get reported — so a lucky
one-off run never gets mistaken for a real reproduction.

> Status: **the loop is complete**. It reads a real PDF, a real LLM builder
> writes and runs real experiments with provenance, and a second real LLM
> skeptic gates every claim. The mock brains are still there on purpose — with
> no API key the whole loop runs end to end offline, so you can watch it work
> before spending a token.

---

## Documentation

| doc | what it covers |
|-----|----------------|
| [RESULTS.md](RESULTS.md) | what the grokking paper claims vs. what the runs verified (with real numbers), plus the data-leak catch and honest limitations |
| [ARCHITECTURE.md](ARCHITECTURE.md) | both agent prompts dissected, every tool's JSON in/out, and how data flows through the loop |
| [ROADMAP.md](ROADMAP.md) | can an agent verify *any* paper? the four-verdict reframe and the Phase 0→5 path |
| [`architecture.excalidraw`](architecture.excalidraw) | the component diagram (open at <https://excalidraw.com>) |

---

## Why this design (in plain terms)

Three decisions make this look like real engineering, not a demo:

**1. Two brains, not one — adversaries by design.**
One AI (the *builder*) does the work and says "I reproduced it." A second AI
(the *skeptic*) tries to prove it wrong. Like a **student and a strict
examiner**: because they want different things, mistakes get caught that a
"mark your own homework" single AI would wave through.

**2. The builder can't act except through a gate.**
Every action the builder takes goes through one checkpoint (`dispatch` in
[`registry.py`](registry.py)). Like a **bank teller** — you don't walk into the
vault, you ask, and only approved transactions happen. Nothing runs that the
system wasn't designed to allow.

**3. State lives outside the agents — in memory.**
What the agent believes and every number it produced are written to JSON files
(the **hypothesis ledger** and **provenance log** in [`ledger.py`](ledger.py)),
not kept in an LLM's short-term memory. Like a **lab notebook**: a run can last
days, pause, resume, and never lose track of what it already knows.

One line: *two AIs keep each other honest, the acting AI is on a leash, and the
important facts live in a notebook instead of being trusted to memory.*

---

## How it works (the loop)

```
builder proposes  ->  skeptic doubts  ->  loop until it holds  ->  report
```

1. **read paper** – learn the recipe to reproduce
2. **write code + run experiment** – with a specific seed
3. **log result + provenance** – every number stamped with how it was made
4. **propose claim** – "I reproduced it"
5. **skeptic checks** – e.g. *"one seed is luck — rerun with three"*
   - not convinced → back to step 2 with lower confidence
   - convinced → step 6
6. **report** – reproduced, or an honest explanation of the gap

See [`architecture.excalidraw`](architecture.excalidraw) for the component
diagram (open it at <https://excalidraw.com> → File → Open).

---

## Files

| file | role | organizer analogy |
|------|------|-------------------|
| [`run.py`](run.py) | orchestrator: drives both brains, enforces the gate | `run.py` |
| [`agent.py`](agent.py) | the builder's think→act→observe loop | `agent.py` |
| [`registry.py`](registry.py) | tool menu + `dispatch` allow-list gate | `registry.py` |
| [`research_tools.py`](research_tools.py) | the builder's tools (read/write/run/log) | `file_tools.py` |
| [`ledger.py`](ledger.py) | memory: hypothesis ledger + provenance log | `.organizer_log.json` |
| [`skeptic.py`](skeptic.py) | the second (adversarial) brain | the human `yes/no` gate |
| [`brain.py`](brain.py) | the LLM calls (real OpenRouter + Gemini, mock fallback) | `brain_gemini.py` |

---

## Run it

```bash
pip install -r requirements.txt
```

**Live** — put your key in a local `.env` (loaded automatically at startup):

```bash
echo OPENROUTER_API_KEY=sk-or-... > .env
python run.py --smoke     # small, fast experiment — confirms the pipeline first
python run.py             # the full reproduction attempt
```

Start with `--smoke`: it tells the builder to write a tiny, low-step experiment
that finishes in seconds, so you learn whether the loop holds together before
paying for a real training run. `python run.py <dir>` puts the ledger, the
experiments and the report in `<dir>` instead of `workspace/`.

`run.py` picks each brain by which key is present — `OPENROUTER_API_KEY` first,
then `GEMINI_API_KEY` for the builder — and prints which one it chose.

**Offline** — with no key set, both brains fall back to mocks and the run still
completes end to end. You'll see the builder claim a reproduction off one seed,
the skeptic reject it, the builder run two more seeds, the skeptic accept, and a
`report.json` get written into `workspace/`. No API key or GPU needed.

With a live brain that exact path varies — it's a real model deciding how many
seeds to run and a real reviewer deciding whether to believe it.

---

## How it got built (four steps, in order)

1. ~~**Real builder brain**~~ — DONE. [`brain.py`](brain.py) has real
   OpenRouter (DeepSeek etc.) and Gemini brains; [`run.py`](run.py) auto-picks by
   API key, falling back to the mock. Set `OPENROUTER_API_KEY` or `GEMINI_API_KEY`.
2. ~~**Real experiment**~~ — DONE. `run_experiment` in
   [`research_tools.py`](research_tools.py) now executes the script as a
   subprocess (seed via `sys.argv[1]`), parses its `RESULT {json}` line, and logs
   a code hash for reproducibility. (Needs `pip install torch` to run real
   training.)
3. ~~**Real paper reading**~~ — DONE. `read_paper` in
   [`research_tools.py`](research_tools.py) extracts text from the paper's PDF
   (via `pypdf`) and returns a section by heading/keyword; the paper is set in
   [`run.py`](run.py) (`papers/grokking.pdf`). Falls back to canned if missing.
4. ~~**Real skeptic**~~ — DONE. [`skeptic.py`](skeptic.py) now has a real
   OpenRouter skeptic prompted with the whole `SKEPTIC_SYSTEM` checklist, which
   returns a JSON verdict (a parse failure fails safe to REJECT); [`run.py`](run.py)
   picks it when `OPENROUTER_API_KEY` is set, else the seed-count mock. It is
   prompted with all five checks but only has the evidence to settle one — see
   [Known gaps](#known-gaps).

**All four TODOs are done.** The agent reads a real PDF, a real LLM builder runs
real experiments with provenance, and a real LLM skeptic gates every claim.

Start with **one cheap, famous paper** — *grokking* (Power et al., 2022) is
ideal: a tiny model, a single GPU, and a dramatic delayed jump that gives the
skeptic plenty to probe.

---

## Known gaps

Honest list of what the finished loop does *not* yet do.

**1. ~~The skeptic sees almost none of the evidence.~~ FIXED.**
`ledger.py` now has a `results()` accessor and `summary()` returns the real
per-seed provenance rows (value, `code_version`, `settings`, `runs`), and
`_build_review_prompt` in [`skeptic.py`](skeptic.py) hands them to the skeptic as
a `LOGGED RESULTS` section. So checks #1–#4 are now backed by the actual logged
numbers, not the builder's self-report. *Still open:* check #5 ("settings match
the paper") has no reference target — the skeptic sees the run's settings but not
the paper's lr/weight-decay/steps to compare against. **Next:** pass the paper's
target settings into the review prompt.

**2. ~~Only a stand-in experiment / too few steps.~~ LARGELY DONE.**
A live builder writes and runs a real 2-layer transformer on modular addition;
full 20,000-step runs on a GPU reproduced the grokking jump (test → ~1.0 at step
1,800 with 50% data, ~5,000 with 30% data — see [RESULTS.md](RESULTS.md)). The
mock's `exp.py` is still an arithmetic stand-in on purpose, so the loop runs
offline with no GPU.

**3. Gemini is builder-only.** `pick_skeptic_brain` in [`run.py`](run.py) checks
only `OPENROUTER_API_KEY`, so a Gemini-only setup gets a live builder reviewed
by the mock seed-count skeptic. Working as written, not a bug — but worth
knowing which gate you're actually running.

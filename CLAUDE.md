# Working rules — paper-agent

How Claude works with me on this project. Follow these every session.

Context: I'm a beginner building this as a resume project. The goal is not just
working code — it's that **I understand every piece**. Optimise for my
understanding, not for finishing fast.

## Rule 1 — Log every decision → `Decisions.md`

Whenever you change code, append an entry to `Decisions.md` with the decision
**and the reasoning**. No silent decisions. Each entry must cover, where relevant:
- why this library over the alternatives
- why this pattern / design
- why this tradeoff was accepted (and what was given up for it)
- why this approach over another one

## Rule 2 — Keep the execution map → `flow.md`

Keep `flow.md` current: how execution **actually travels** through the code.
- the entry point
- the execution order (what runs, in what order)
- what function calls what, across modules
- which part of the path we are modifying right now ("Changed this session")

Update it whenever the flow changes.

## Rule 3 — Teach-back quiz

Principle: **if I can't explain what the code does in my own words, I haven't
understood it.** So at the end of a session where we changed or learned code —
or whenever I ask — give me a short quiz (3–6 questions) on what we covered. Ask,
wait for my answers, then correct me and fill the gaps. Probe; don't just tell me
I'm right.

## How this plays out each session

- Explain what you'll change and *why* **before** editing.
- Prefer small, reviewable changes over big ones.
- After a change: update `Decisions.md` and `flow.md`, then offer the quiz.
- Use the real code/data, not invented examples.

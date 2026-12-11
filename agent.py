"""The builder's loop: think -> act -> observe, until it stops asking for tools.

This is lifted almost verbatim from the file organizer — the loop doesn't know
or care that the tools are now about research. That's the point of keeping the
brain/tool/registry split clean.
"""
import json
from registry import TOOL_SCHEMAS, dispatch

BUILDER_SYSTEM = """You are a careful ML-reproduction engineer. You investigate a
paper ONLY through the provided tools — never invent numbers.

Work step by step: read the paper, write an experiment, run it (with SEVERAL
seeds, not one), then record a belief in the ledger with an honest confidence.
A single run is never enough evidence. When you state a claim, say how confident
you are and why. If your numbers differ from the paper's, say so and explain the
likely reason instead of pretending they match.

Every experiment script you write MUST read its seed from sys.argv[1] and print
its metrics on one line, e.g.:
  RESULT {"final_test_accuracy": 0.98, "jump_step": 9600, "settings": {"lr": 0.001}}
run_experiment reads that line — no RESULT line means no result."""


def run_agent(brain, tools, question, max_steps=30, trace=True):
    """Drive the builder until it stops asking for tools.

    max_steps is 30, not 12, because 12 was measured to be too tight: in one
    full run, 3 of 5 rounds hit the limit mid-investigation and were cut off
    before the builder could record a belief or state a claim. A thorough round
    is read_paper + write_code + one step per seed + revisions + update_ledger,
    which passes 12 as soon as it runs more than a few seeds. Each step is one
    LLM call, so this is a cost ceiling as much as a safety one.
    """
    messages = [{"role": "user", "content": question}]
    if trace: print(f"\n BUILDER TASK: {question}\n" + "-" * 64)

    for step in range(1, max_steps + 1):
        resp = brain(BUILDER_SYSTEM, TOOL_SCHEMAS, messages)      # THINK
        assistant_turn = {"role": "assistant", "content": resp.content}
        # Some providers (e.g. Gemini) require their ORIGINAL turn object to be
        # replayed verbatim; a brain may stash it as _raw. Others rebuild fine.
        raw = getattr(resp, "_raw", None)
        if raw is not None:
            assistant_turn["_raw"] = raw
        messages.append(assistant_turn)

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if trace:
            for b in resp.content:
                if b.type == "text" and b.text.strip():
                    print(f" [step {step}] think:   {b.text.strip()}")

        if resp.stop_reason != "tool_use":                       # done this round
            answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
            if not answer:
                # A silent turn is not a claim. Returning "" sent the skeptic an
                # empty string to review, which it could only reject — and the
                # report then recorded a blank final_claim.
                answer = ("(builder ended its turn with no text — no claim stated. "
                          "Judge the ledger and provenance on their own.)")
            if trace: print("-" *   64 + f"\n BUILDER CLAIM: {answer}\n")
            return answer

        results = []
        for tu in tool_uses:                                     # ACT
            out = dispatch(tools, tu.name, tu.input)
            if trace:
                print(f" [step {step}] act:     {tu.name}({json.dumps(tu.input)})")
                print(f" [step {step}] observe: {json.dumps(out, default=str)[:120]}")
            results.append({"type": "tool_result", "tool_use_id": tu.id,
                            "name": tu.name,   # Gemini needs it; Claude ignores it
                            "content": json.dumps(out, default=str)})
        messages.append({"role": "user", "content": results})     # OBSERVE

    # Loud, not silent: this used to return quietly, so a truncated round was
    # indistinguishable in the log from a round that genuinely finished.
    cut = (f"(stopped: hit the {max_steps}-step limit before stating a claim — "
           "this round was cut off mid-investigation, so the ledger and "
           "provenance below may be incomplete rather than final.)")
    if trace: print("-" * 64 + f"\n BUILDER CLAIM: {cut}\n")
    return cut

"""The SECOND brain — the adversary.

Its only job: try to prove the builder's claim is premature. It reads the same
memory the builder wrote (the ledger + provenance) and either accepts the claim
or sends back a critique that forces more work. This is the research-world
version of the file organizer's human approval gate.
"""
import os, json

# The checklist the skeptic runs against EVERY "I reproduced it" claim.
# This IS the system prompt for the real LLM skeptic.
SKEPTIC_SYSTEM = """You are a harsh, fair ML reviewer. Given a reproduction claim
and its evidence, find the strongest reason it is NOT yet trustworthy. Check:
  1. Enough seeds? One run can be luck — demand >= 3 unless told otherwise.
  2. Right metric? Test/validation accuracy, not training accuracy.
  3. No data leakage. Every run carries a `leakage_warnings` list computed from
     its own curve — read it. A non-empty list is grounds to REJECT unless the
     builder has explained it. Even when it is empty, check the ORDER yourself:
     honest learning fits TRAIN first and generalizes much later, so held-out
     accuracy that arrives before or alongside train accuracy means the answer
     was reachable from the input. Judge the curve's named train_acc/test_acc
     keys; do not assume a column order.
  4. Trained long enough? Grokking-style jumps appear late.
  5. Settings match the paper (lr, weight decay, steps)?
If every check passes, ACCEPT. Otherwise REJECT with one concrete next action.
Reply with ONLY a JSON object: {"accepted": true|false, "critique": "<text>"}."""

MIN_SEEDS = 3


def review_claim(skeptic_brain, claim, ledger):
    """Return {'accepted': bool, 'critique': str} by asking the skeptic brain
    (mock rule, or a real LLM) to judge the claim against the evidence."""
    return skeptic_brain(claim, ledger)


# ---- the REAL skeptic: a second LLM that runs the full checklist ----

def _build_review_prompt(claim, ledger):
    """Hand the skeptic the claim plus ALL the evidence from memory — so it
    judges what was actually recorded, not what the builder says it did."""
    s = ledger.summary()
    return (f"CLAIM:\n{claim}\n\n"
            f"HYPOTHESIS LEDGER (the builder's self-report — do NOT take on "
            f"trust):\n{json.dumps(s['hypotheses'], indent=2)}\n\n"
            f"LOGGED RESULTS (the ACTUAL recorded metrics per run — judge THESE):"
            f"\n{json.dumps(s['results'], indent=2)}\n\n"
            f"EVIDENCE: {s['provenance_count']} run(s) logged; "
            f"distinct seeds seen = {s['seeds_seen']}.\n\n"
            "Is this claim trustworthy yet? Reply with ONLY the JSON object.")


def _parse_verdict(text):
    """Pull the {accepted, critique} JSON out of the model's reply. If it didn't
    answer cleanly, fail SAFE — reject, so a garbled reply never passes a claim."""
    try:
        obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
        return {"accepted": bool(obj.get("accepted", False)),
                "critique": str(obj.get("critique", "")).strip() or "(no critique)"}
    except Exception:
        return {"accepted": False,
                "critique": "could not parse skeptic reply: " + text[:200]}


def make_openrouter_skeptic_brain(model="deepseek/deepseek-v4.1-flash-1017",
                                  max_tokens=5000):
    """A real adversarial skeptic via OpenRouter. No tools — it just reads the
    claim + evidence and returns a verdict. Reads OPENROUTER_API_KEY.

    max_tokens must cover the model's hidden REASONING as well as the JSON we
    actually read, and the reasoning dominates: a measured review spent 271 of
    its 361 output tokens thinking and only ~90 on the verdict itself. The old
    400 ceiling cleared that by 39 tokens, so a slightly longer critique got cut
    off mid-JSON and died in the parse — which fails safe to REJECT and sends
    the builder back to re-run experiments for no reason. Billing is on tokens
    produced, not on this ceiling, so the headroom costs nothing.
    """
    from openai import OpenAI
    from brain import _call_with_backoff
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ.get("OPENROUTER_API_KEY"))

    def brain(claim, ledger):
        resp = _call_with_backoff(lambda: client.chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "system", "content": SKEPTIC_SYSTEM},
                      {"role": "user", "content": _build_review_prompt(claim, ledger)}]))
        choice = resp.choices[0]
        # Name this failure instead of letting it masquerade as a bad reply.
        if choice.finish_reason == "length":
            return {"accepted": False,
                    "critique": (f"skeptic hit the {max_tokens}-token ceiling before "
                                 "finishing its JSON — raise max_tokens, don't read "
                                 "this as a real objection")}
        return _parse_verdict(choice.message.content or "")

    return brain


def make_mock_skeptic_brain():
    """Deterministic skeptic: rejects until >= MIN_SEEDS distinct seeds exist."""
    def brain(claim, ledger):
        seeds = ledger.seeds_for("final_test_accuracy")
        if len(seeds) < MIN_SEEDS:
            return {"accepted": False,
                    "critique": (f"You have {len(seeds)} seed(s) ({seeds}). "
                                 f"One or two runs can be luck — rerun with at least "
                                 f"{MIN_SEEDS} distinct seeds and confirm the jump holds.")}
        return {"accepted": True,
                "critique": f"Satisfied: jump reproduced across seeds {seeds}."}
    return brain

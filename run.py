"""The ORCHESTRATOR — the conductor.

It drives the two brains and enforces the gate:
  builder proposes  ->  skeptic doubts  ->  loop until it holds  ->  report.

Each brain is chosen by which API key is in the environment (loaded from a local
.env below); with no key at all, both fall back to mocks and the loop still runs
end to end offline.

    python run.py                 # full attempt, in ./workspace
    python run.py --smoke         # small/fast experiment: check the pipeline first
    python run.py <dir>           # use <dir> as the workspace instead
"""
import os, sys, json

# A live model writes characters the Windows console's default cp1252 can't
# encode (approx signs, arrows, ellipses), and a bare print() would kill the
# whole run over a cosmetic byte. Print UTF-8 and substitute anything the
# terminal can't show.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):      # not a real tty / already wrapped
        pass

# Load secrets from a local .env file (e.g. OPENROUTER_API_KEY) into the
# environment BEFORE anything reads them. No-op if python-dotenv isn't installed.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from ledger import Ledger
from research_tools import ResearchTools
from agent import run_agent
import brain as brains
from skeptic import review_claim, make_mock_skeptic_brain

MAX_ROUNDS = 4


def pick_builder_brain():
    """Use whichever provider's API key is present; else the mock (no key).
    OpenRouter is checked first (preferred)."""
    if os.environ.get("OPENROUTER_API_KEY"):
        print("builder brain: OpenRouter / deepseek-v4.1-flash-1017 (live)")
        return brains.make_openrouter_builder_brain()
    if os.environ.get("GEMINI_API_KEY"):
        print("builder brain: Gemini (live)")
        return brains.make_gemini_builder_brain()
    print("builder brain: MOCK (no OPENROUTER/GEMINI key)")
    return brains.make_mock_builder_brain()


def pick_skeptic_brain():
    """Real LLM skeptic when an OpenRouter key is present; else the seed-count rule."""
    if os.environ.get("OPENROUTER_API_KEY"):
        from skeptic import make_openrouter_skeptic_brain
        print("skeptic brain: OpenRouter / deepseek-v4.1-flash-1017 (live)")
        return make_openrouter_skeptic_brain()
    print("skeptic brain: MOCK (seed-count rule)")
    return make_mock_skeptic_brain()


def write_report(workspace, ledger, claim, verdict):
    report = {
        "final_claim": claim,
        "accepted_by_skeptic": verdict["accepted"],
        "skeptic_note": verdict["critique"],
        "ledger": ledger.summary(),
    }
    path = os.path.join(workspace, "report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("=" * 64)
    print("FINAL REPORT  ->", path)
    print(json.dumps(report, indent=2))
    return report


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    args  = [a for a in sys.argv[1:] if not a.startswith("--")]
    workspace = args[0] if args else "workspace"
    smoke = "--smoke" in flags                   # quick/cheap first test

    paper   = "papers/grokking.pdf"   # the PDF to reproduce (falls back to canned if missing)
    ledger  = Ledger(workspace)
    tools   = ResearchTools(workspace, ledger, paper_path=paper)
    builder = pick_builder_brain()               # OpenRouter / Gemini / mock
    skeptic = pick_skeptic_brain()               # real LLM skeptic / mock

    task = ("Reproduce this paper claim: a tiny transformer on modular addition "
            "shows test accuracy jumping to ~99% near step 10k ('grokking').")
    if smoke:
        task += ("\n\nThis is a QUICK SMOKE TEST: write a SMALL, FAST experiment — "
                 "a tiny model and a low step count (e.g. 1000-2000 steps) so it "
                 "finishes in well under a minute. We only want to confirm the "
                 "pipeline runs end to end, not fully reproduce the jump.")

    # Builder investigates and makes a first claim.
    claim = run_agent(builder, tools, task)

    # THE GATE: skeptic reviews; loop back to the builder until the claim holds.
    verdict = {"accepted": False, "critique": ""}
    for rnd in range(1, MAX_ROUNDS + 1):
        verdict = review_claim(skeptic, claim, ledger)
        print(f"\n SKEPTIC (round {rnd}): "
              f"{'ACCEPT' if verdict['accepted'] else 'REJECT'} — {verdict['critique']}\n")
        if verdict["accepted"]:
            break
        # Builder responds to the critique and gathers more evidence.
        claim = run_agent(builder, tools,
                          f"{task}\n\nSkeptic rejected your claim: {verdict['critique']}\n"
                          f"Address it, then restate your claim.")

    write_report(workspace, ledger, claim, verdict)


if __name__ == "__main__":
    main()

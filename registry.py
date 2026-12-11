"""The contract between the builder AI and its tools.

TOOL_SCHEMAS is the only menu the AI sees. dispatch() is the gate that refuses
anything not on the menu. Same pattern as the file organizer — the allow-list
IS the schema list, so the two can never drift apart.
"""

TOOL_SCHEMAS = [
    {
        "name": "read_paper",
        "description": "Read the paper's PDF. `section` is a heading name or "
                       "keyword to locate (e.g. 'method', 'results', "
                       "'hyperparameters', 'weight decay'); use 'all' for the "
                       "whole paper. Call this FIRST to learn the recipe you must "
                       "reproduce (model, dataset, lr, steps, the claimed result). "
                       "IMPORTANT — one call does NOT show you the whole paper. "
                       "The reply gives `paper_chars` (total size), `offset` (where "
                       "this window starts), `next_offset` (pass it back to read "
                       "the following window), and `keyword_hits` (EVERY position "
                       "of your keyword). A keyword lands on its FIRST hit, which "
                       "is often just an inline cross-reference like 'see Appendix "
                       "A.1' rather than the section itself — so if the text you get "
                       "is not what you wanted, re-call with offset set to a later "
                       "entry from `keyword_hits`. The appendix with the exact "
                       "architecture and optimizer settings is near the END of the "
                       "paper: reach it with offset, not with 'all'.",
        "input_schema": {"type": "object", "properties": {
            "section": {"type": "string",
                        "description": "heading/keyword to find, or 'all'"},
            "offset":  {"type": "integer",
                        "description": "character position in the WHOLE paper to "
                                       "read from; overrides `section`. Use a value "
                                       "from `keyword_hits` or `next_offset`."},
            "max_chars": {"type": "integer",
                          "description": "window size to return (default 6000)"}},
            "required": []},
    },
    {
        "name": "write_code",
        "description": "Save a Python experiment script into the workspace.",
        "input_schema": {"type": "object", "properties": {
            "filename": {"type": "string", "description": "bare name, e.g. 'exp.py'"},
            "code":     {"type": "string", "description": "the full script source"}},
            "required": ["filename", "code"]},
    },
    {
        "name": "run_experiment",                                                                                                         
        "description": "Run a saved script with a given random seed and get its "
                       "metrics back. Expensive — this trains the model. The "
                       "script you wrote MUST (1) read the seed from sys.argv[1], "
                       "and (2) print its metrics on ONE line like: "
                       "RESULT {\"final_test_accuracy\": 0.98, \"train_accuracy\": 1.0, "
                       "\"jump_step\": 9600, \"settings\": {\"lr\": 0.001, "
                       "\"weight_decay\": 1.0, \"steps\": 50000}, "
                       "\"curve\": [{\"step\": 600, \"train_acc\": 1.0, "
                       "\"test_acc\": 0.0108}]}. "
                       "final_test_accuracy MUST be a real number from a HELD-OUT "
                       "test split (disjoint from train) — a run with none is "
                       "rejected. 'settings' MUST include an integer 'steps' (the "
                       "budget you actually trained) or the run is rejected: a "
                       "reviewer cannot check your settings against the paper "
                       "without it. If you report a 'curve' it MUST be objects with "
                       "NAMED keys, never bare [step, a, b] arrays — a reviewer "
                       "reading unlabeled columns in the wrong order will mistake "
                       "memorization for data leakage and reject a correct result. "
                       "Every result is audited for an ANSWER LEAK and any "
                       "warnings come back in `leakage_warnings` (also logged to "
                       "provenance, so the reviewer sees them too). To pass the "
                       "audit, 'settings' must also carry the class count as "
                       "'n_classes' (or 'p'/'modulus') so chance can be computed, "
                       "'n_train' and 'n_test', and 'split_disjoint': true from an "
                       "actual assertion in your script that the train and test "
                       "index sets do not intersect. The audit reads your labelled "
                       "curve and flags held-out accuracy that arrives before or "
                       "alongside train accuracy — if the answer is reachable from "
                       "the input, the model copies it instead of learning, and "
                       "test accuracy looks perfect almost immediately. "
                       "Run several seeds before claiming a result.",
        "input_schema": {"type": "object", "properties": {
            "filename": {"type": "string"},
            "seed":     {"type": "integer", "description": "random seed (run several!)"}},
            "required": ["filename"]},
    },
    {
        "name": "update_ledger",
        "description": "Record or update a belief: the claim, your confidence "
                       "(none/low/medium/high), its status, and the evidence.",
        "input_schema": {"type": "object", "properties": {
            "hypothesis_id": {"type": "string", "description": "e.g. 'H1'"},
            "claim":         {"type": "string"},
            "confidence":    {"type": "string"},
            "status":        {"type": "string", "description": "untested/testing/reproduced/failed"},
            "evidence":      {"type": "array",  "items": {"type": "string"}}},
            "required": ["hypothesis_id"]},
    },
]

_ALLOWED = {s["name"] for s in TOOL_SCHEMAS}


def dispatch(tools, name, args):
    """Run a named tool ONLY if it's on the allow-list. Errors become data so
    one bad call never kills the loop."""
    if name not in _ALLOWED:
        return {"error": f"tool '{name}' is not available"}
    method = getattr(tools, name, None)
    if method is None:
        return {"error": f"unknown tool '{name}'"}
    try:
        return method(**args)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

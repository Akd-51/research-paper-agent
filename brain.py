"""The 'brains' — the LLM calls.

A brain has the signature brain(system, tool_schemas, messages) -> response,
where response has .stop_reason and .content (a list of text / tool_use blocks).
This is the SAME shape the file organizer used, so the loop in agent.py is
identical.

Three brains live here, all sharing that one signature: two real ones —
make_openrouter_builder_brain (DeepSeek etc. via the OpenAI-format API) and
make_gemini_builder_brain — plus make_mock_builder_brain, a scripted stand-in so
the whole project RUNS with no API key. run.py picks by which key is set.
(The skeptic's own brains live in skeptic.py.)
"""
import os, json, time
from types import SimpleNamespace as NS


def _tool(id, name, inp): return NS(type="tool_use", id=id, name=name, input=inp)
def _text(t):             return NS(type="text", text=t)


def _call_with_backoff(fn, tries=3, base=8):
    """Retry an LLM call through transient rate-limit / overload errors.
    (Hard quota exhaustion still raises — that's an account limit, not a blip.)"""
    transient = ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded")
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            if attempt == tries - 1 or not any(t in str(e) for t in transient):
                raise
            time.sleep(base * (attempt + 1))


def make_mock_builder_brain():
    """A scripted builder: investigates, runs one seed, proposes a claim; then
    (on the next run_agent call, after the skeptic complains) runs two more
    seeds and firms up the claim. This is the deliberate no-key demo path — it
    makes the full builder/skeptic loop observable offline, and it stays."""
    script = [
        # --- round 1: investigate and make a first (over-eager) claim ---
        NS(stop_reason="tool_use", content=[
            _text("Let me read the method."),
            _tool("t1", "read_paper", {"section": "method"})]),
        NS(stop_reason="tool_use", content=[
            _text("I'll write the experiment."),
            _tool("t2", "write_code", {"filename": "exp.py", "code":
                  # a stand-in 'experiment' that obeys the run_experiment contract:
                  # reads the seed from argv[1] and prints a RESULT line. (No GPU.)
                  "import sys, json\n"
                  "seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0\n"
                  "acc = round(0.97 + 0.01 * (seed % 3), 3)\n"
                  "jump = 9000 + (seed * 700) % 3000\n"
                  "print(f'training with seed {seed}...')\n"
                  "print('RESULT ' + json.dumps({'final_test_accuracy': acc,\n"
                  "      'jump_step': jump, 'settings': {'lr': 0.001, 'steps': 50000}}))\n"})]),
        NS(stop_reason="tool_use", content=[
            _text("Running it once."),
            _tool("t3", "run_experiment", {"filename": "exp.py", "seed": 0})]),
        NS(stop_reason="tool_use", content=[
            _text("Looks reproduced on seed 0."),
            _tool("t4", "update_ledger", {"hypothesis_id": "H1",
                  "claim": "test accuracy jumps to ~99% near step 10k",
                  "confidence": "high", "status": "reproduced",
                  "evidence": ["seed 0: acc 0.98, jump ~9k"]})]),
        NS(stop_reason="end_turn", content=[
            _text("I reproduced it: seed 0 hit 0.98 with the jump near step 9k.")]),
        # --- round 2: skeptic demanded more seeds; gather them ---
        NS(stop_reason="tool_use", content=[
            _text("Fair — running seed 1."),
            _tool("t5", "run_experiment", {"filename": "exp.py", "seed": 1})]),
        NS(stop_reason="tool_use", content=[
            _text("And seed 2."),
            _tool("t6", "run_experiment", {"filename": "exp.py", "seed": 2})]),
        NS(stop_reason="tool_use", content=[
            _text("Updating the ledger with all three seeds."),
            _tool("t7", "update_ledger", {"hypothesis_id": "H1",
                  "confidence": "high", "status": "reproduced",
                  "evidence": ["seeds 0,1,2 all jumped at 9k-11k, acc 0.97-0.99"]})]),
        NS(stop_reason="end_turn", content=[
            _text("Reproduced across seeds 0, 1 and 2 — jump at 9k-11k, acc 0.97-0.99.")]),
    ]
    i = {"n": 0}
    def brain(system, tool_schemas, messages):
        if i["n"] >= len(script):
            return NS(stop_reason="end_turn", content=[_text("(builder script exhausted)")])
        r = script[i["n"]]; i["n"] += 1; return r
    return brain


# ========================= REAL BRAIN: Gemini =========================
# Same idea as the file organizer's brain_gemini.py: translate our Anthropic-
# style tools/messages into Gemini's format and back, so the loop never changes.

def _to_gemini_tools(schemas):
    from google.genai import types
    decls = [types.FunctionDeclaration(
        name=s["name"], description=s["description"],
        parameters_json_schema=s["input_schema"]) for s in schemas]
    return [types.Tool(function_declarations=decls)]


def _to_gemini_contents(messages):
    from google.genai import types
    contents = []
    for m in messages:
        # Replay Gemini's ORIGINAL sealed turn when we have it — rebuilding a
        # function_call loses its thought_signature, which the API rejects.
        raw = m.get("_raw") if isinstance(m, dict) else None
        if raw is not None:
            contents.append(raw)
            continue
        role = "user" if m["role"] == "user" else "model"
        c = m["content"]
        if isinstance(c, str):
            contents.append(types.Content(role=role, parts=[types.Part(text=c)]))
            continue
        parts = []
        for b in c:
            btype = b.type if hasattr(b, "type") else b["type"]
            if btype == "text":
                parts.append(types.Part(text=b.text))
            elif btype == "tool_use":
                parts.append(types.Part(function_call=types.FunctionCall(
                    name=b.name, args=b.input)))
            elif btype == "tool_result":
                parts.append(types.Part(function_response=types.FunctionResponse(
                    name=b.get("name", "tool"),
                    response={"result": b["content"]})))
        contents.append(types.Content(role=role, parts=parts))
    return contents


def _from_gemini_response(resp):
    raw = resp.candidates[0].content
    blocks, has_tool = [], False
    for i, p in enumerate(raw.parts or []):
        if getattr(p, "function_call", None):
            has_tool = True
            fc = p.function_call
            blocks.append(_tool(f"call_{i}", fc.name, dict(fc.args or {})))
        elif getattr(p, "text", None):
            blocks.append(_text(p.text))
    return NS(stop_reason=("tool_use" if has_tool else "end_turn"),
              content=blocks, _raw=raw)   # carry the sealed original turn


def make_gemini_builder_brain(model="gemini-3.6-flash"):
    """A real builder brain backed by Gemini. Reads GEMINI_API_KEY from the
    environment."""
    from google import genai
    from google.genai import types
    client = genai.Client()

    def brain(system, tool_schemas, messages):
        resp = _call_with_backoff(lambda: client.models.generate_content(
            model=model,
            contents=_to_gemini_contents(messages),
            config=types.GenerateContentConfig(
                system_instruction=system,
                tools=_to_gemini_tools(tool_schemas),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        ))
        return _from_gemini_response(resp)

    return brain


# ===================== REAL BRAIN: OpenRouter (OpenAI format) =====================
# OpenRouter speaks the OpenAI chat API, so one brain reaches DeepSeek, GPT,
# Llama, etc. — just change the model string. The OpenAI tool format differs
# from Anthropic's, so we translate both directions (same idea as the Gemini
# brain). No thought-signature replay needed here, so we rebuild from blocks.

def _to_openai_tools(schemas):
    """Anthropic tool shape -> OpenAI 'function' shape. Our input_schema is a
    JSON Schema, which is exactly what OpenAI's `parameters` wants."""
    return [{"type": "function", "function": {
        "name": s["name"], "description": s["description"],
        "parameters": s["input_schema"]}} for s in schemas]


def _to_openai(messages, system):
    """Translate the loop's messages into OpenAI chat messages.
    - a tool REQUEST becomes an assistant message with a `tool_calls` list
    - each tool RESULT becomes its own `role: "tool"` message (keyed by id)
    (OpenAI splits results into separate messages; Anthropic bundles them.)"""
    out = [{"role": "system", "content": system}]
    for m in messages:
        role, c = m["role"], m["content"]
        if isinstance(c, str):
            out.append({"role": role, "content": c})
            continue
        if role == "assistant":
            text = "\n".join(b.text for b in c
                             if (b.type if hasattr(b, "type") else b["type"]) == "text")
            tool_calls = []
            for b in c:
                if (b.type if hasattr(b, "type") else b["type"]) == "tool_use":
                    tool_calls.append({"id": b.id, "type": "function",
                                       "function": {"name": b.name,
                                                    "arguments": json.dumps(b.input)}})
            msg = {"role": "assistant", "content": text or None}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            out.append(msg)
        else:  # user turn carrying tool_result dicts
            for b in c:
                bt = b.type if hasattr(b, "type") else b["type"]
                if bt == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "content": b["content"]})
                elif bt == "text":
                    out.append({"role": "user", "content": b.text})
    return out


def make_openrouter_builder_brain(model="deepseek/deepseek-v4.1-flash-1017",
                                  max_tokens=8000):
    """A real builder brain via OpenRouter. Reads OPENROUTER_API_KEY. Swap
    `model` for any tool-capable id from openrouter.ai/models.

    max_tokens is 8000, not 2048, because this ceiling covers the model's hidden
    reasoning AND the whole experiment script, which arrives as tool-call
    arguments. At 2048 the builder degraded its own work to fit: it wrote
    scripts of 1778/4522/5364 bytes across FIVE write_code attempts in a single
    round and said so out loud "The message is getting truncated. Let me write
    a more compact script." A 5.3KB script is ~1800 tokens of escaped source
    before reasoning. Same failure as the skeptic's old 400-token cap; billing
    is on tokens produced, not on this ceiling, so the headroom is free.
    """
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ.get("OPENROUTER_API_KEY"))

    def brain(system, tool_schemas, messages):
        resp = _call_with_backoff(lambda: client.chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=_to_openai(messages, system),
            tools=_to_openai_tools(tool_schemas), tool_choice="auto"))
        msg = resp.choices[0].message
        blocks = []
        if msg.content:
            blocks.append(_text(msg.content))
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            blocks.append(_tool(tc.id, tc.function.name, args))
        stop = "tool_use" if msg.tool_calls else "end_turn"
        return NS(stop_reason=stop, content=blocks)

    return brain

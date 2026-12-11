"""The builder agent's HANDS — the tools it can call.

Same idea as the file-organizer's FileTools: each method is small, returns a
dict, and never crashes the loop. The expensive one (run_experiment) is the
only thing that actually burns compute.

Every method here is SAFE to expose to the AI. If you later add a dangerous
one (e.g. delete_workspace), do NOT list it in registry.py — keep it code-only,
exactly like apply_plan in the file organizer.
"""
import os, sys, re, json, time, hashlib, subprocess


def _parse_result_line(stdout):
    """Find the LAST line that looks like `RESULT {...}` and parse its JSON.
    Scanning from the end means late/final metrics win over earlier ones."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("RESULT "):
            try:
                return json.loads(line[len("RESULT "):])
            except json.JSONDecodeError:
                return None
    return None


_CANNED = {   # fallback when no real PDF is configured (keeps the mock runnable)
    "method": ("Tiny transformer on modular addition (mod 97). "
               "lr=0.001, weight_decay=1.0, train for 50000 steps. "
               "Claim: test accuracy jumps to ~99% near step 10000."),
    "results": "Test accuracy stays ~0 until a sudden jump near step 10k, then ~99%.",
}


def _despace_caps(text):
    """pypdf renders small-caps headings with the first letter split off:
    "A.1 A DDITIONAL E XPERIMENTS". Rejoin them so a search for "additional
    experiments" can actually match the heading it is looking for."""
    return re.sub(r"\b([A-Z]) ([A-Z]{2,})", r"\1\2", text)


_FIT = 0.99          # "has fit this split"
_CHANCE_MULT = 10    # how far above chance counts as knowing something


def _leakage_audit(curve, settings):
    """Look for the fingerprint of an ANSWER LEAK in a training curve.

    A leak is when the answer is reachable from the input, so the model scores
    high on held-out data without learning the task. It is the one bug that
    makes your numbers better, which is why nothing else in this file catches
    it: there is no crash and no missing field, just a suspiciously good result.
    This agent hit it for real — an early script put the answer token `c` at the
    very position the prediction was read from, and causal attention let the
    model copy it straight through: 100% test accuracy by step 200.

    The giveaway is ORDER. Honest grokking memorizes FIRST and generalizes much
    later (train fit at step 400, test at 9600). A leak collapses or inverts
    that gap, because nothing had to be learned. So read the order off the
    curve, which is already required to carry named train_acc/test_acc keys —
    never off self-reported summary fields, whose names drift between scripts.

    Returns a list of plain-language warnings; empty means nothing suspicious.
    """
    pts = [p for p in (curve or []) if isinstance(p, dict)
           and isinstance(p.get("step"), (int, float))
           and isinstance(p.get("train_acc"), (int, float))
           and isinstance(p.get("test_acc"), (int, float))]
    if not pts:
        return ["no usable train/test curve, so no leakage check could run"]
    pts.sort(key=lambda p: p["step"])
    warns = []

    # 1. Did it generalize no later than it memorized? Backwards or simultaneous
    #    means the answer was reachable, not that learning was fast.
    fit_tr = next((p["step"] for p in pts if p["train_acc"] >= _FIT), None)
    fit_te = next((p["step"] for p in pts if p["test_acc"] >= _FIT), None)
    if fit_te is not None and (fit_tr is None or fit_te <= fit_tr):
        warns.append(
            f"LEAK SUSPECTED: held-out accuracy reached {_FIT} at step {fit_te}, "
            f"train accuracy at step {fit_tr} — generalizing before or together "
            "with memorizing is the signature of the answer being an input, not "
            "of grokking. Check what the model can see at the position you read "
            "the prediction from.")

    # 2. Was it already far above chance before anything could be learned?
    classes = next((settings.get(k) for k in ("n_classes", "p", "modulus")
                    if isinstance(settings.get(k), int)), None)
    if classes and classes > 1:
        chance = 1.0 / classes
        t0 = pts[0]
        if t0["test_acc"] > _CHANCE_MULT * chance:
            warns.append(
                f"LEAK SUSPECTED: the first evaluation (step {t0['step']}) already "
                f"scores {t0['test_acc']:.4f} on held-out data against chance "
                f"{chance:.4f} ({_CHANCE_MULT}x). Before training has done any "
                "real work, held-out accuracy should sit at chance.")
    else:
        warns.append("settings name no class count (n_classes / p / modulus), so "
                     "the chance baseline is unknown and held-out accuracy cannot "
                     "be compared against guessing")

    # 3. Can the split be accounted for at all? Counts cannot prove disjointness,
    #    so the script has to assert it and say that it did.
    n_tr, n_te = settings.get("n_train"), settings.get("n_test")
    if not (isinstance(n_tr, int) and isinstance(n_te, int) and n_tr > 0 and n_te > 0):
        warns.append("settings omit n_train / n_test, so the split cannot be "
                     "sized or checked")
    if settings.get("split_disjoint") is not True:
        warns.append("the script does not report split_disjoint=true, so nothing "
                     "confirms the train and test sets share no example (assert it "
                     "in the script and report it)")
    return warns


def _slice_section(full, keyword, window=4000):
    """Best-effort: pull the chunk of the paper most relevant to `keyword`.
    PDFs have no reliable structure, so this is a heuristic, not exact parsing:
    find a short heading-like line containing the keyword and return text up to
    the next heading; else return a window around the first keyword hit; else
    the start of the paper."""
    lines = full.splitlines()
    kw = keyword.lower()
    # candidate heading lines: short, non-empty (e.g. "3 Method", "Results")
    head_idx = [i for i, ln in enumerate(lines)
                if 0 < len(ln.strip()) <= 60 and ln.strip()[0:1].isalnum()]
    for pos, i in enumerate(head_idx):
        if kw in lines[i].lower():
            end = head_idx[pos + 1] if pos + 1 < len(head_idx) else len(lines)
            chunk = "\n".join(lines[i:end])
            if len(chunk) >= 200:        # a real section, not a stray short line
                return chunk
            break                        # fragment only -> use the window below
    hit = full.lower().find(kw)
    if hit != -1:
        start = max(0, hit - window // 2)
        return full[start:start + window]
    return full[:window]


class ResearchTools:
    def __init__(self, workspace, ledger, paper_path=None):
        self.workspace = workspace
        self.ledger = ledger
        self.paper_path = paper_path          # the PDF to reproduce (optional)
        self._paper_text = None               # cache: extract the PDF only once
        self.exp_dir = os.path.join(workspace, "experiments")
        os.makedirs(self.exp_dir, exist_ok=True)

    def _extract_paper_text(self):
        if self._paper_text is None:
            from pypdf import PdfReader
            reader = PdfReader(self.paper_path)
            self._paper_text = "\n".join(p.extract_text() or "" for p in reader.pages)
        return self._paper_text

    def read_paper(self, section="all", max_chars=6000, offset=0):
        """Read the configured paper PDF. (The agent's EYES.)

        `section` is a heading name or keyword to locate; `offset` reads from a
        character position in the WHOLE paper and wins over `section`.

        offset exists because keyword search alone could not reach the appendix,
        which cost three rejected rounds. Two reasons it failed:
          * "all" returned only the first max_chars of a 29k-char paper, and the
            appendix is ~60% in — permanently out of reach.
          * a keyword lands on its FIRST occurrence, which for "A.1" is the
            inline cross-reference "see Appendix A.1." in the body, not the
            appendix itself.
        So every reply now reports `paper_chars`, `next_offset`, and every
        `keyword_hits` position, and the builder can jump straight to any of
        them. Falls back to a canned recipe if no PDF is set.
        """
        # No real paper configured -> canned text, so the mock still runs.
        if not self.paper_path or not os.path.isfile(self.paper_path):
            if not section or section.lower() in ("all", "full"):
                return {"section": section, "source": "canned",
                        "text": "\n\n".join(_CANNED.values())}
            text = _CANNED.get(section)
            if text is None:
                return {"error": f"no section '{section}' (canned has method/results)"}
            return {"section": section, "source": "canned", "text": text}

        try:
            full = self._extract_paper_text()
        except Exception as e:
            return {"error": f"could not read PDF: {type(e).__name__}: {e}"}

        # Where every occurrence of the keyword actually is, so a bad first
        # guess is recoverable: re-call with offset=<one of these>.
        hits = []
        if section and section.lower() not in ("all", "full"):
            needle = section.lower()
            hay = _despace_caps(full).lower()
            hits = [i for i in range(len(hay)) if hay.startswith(needle, i)][:40]

        if offset:                      # explicit navigation wins
            start = max(0, min(int(offset), len(full)))
            window, base = full[start:start + max_chars], start
        elif hits:                      # keyword: start at its first occurrence
            start = max(0, hits[0] - 200)
            window, base = full[start:start + max_chars], start
        elif section and section.lower() not in ("all", "full"):
            window, base = _slice_section(full, section)[:max_chars], None
        else:
            window, base = full[:max_chars], 0

        out = {"section": section, "source": os.path.basename(self.paper_path),
               "paper_chars": len(full), "offset": base, "returned": len(window),
               "text": window}
        if base is not None and base + len(window) < len(full):
            out["next_offset"] = base + len(window)   # there IS more after this
        if hits:
            out["keyword_hits"] = hits                # jump to any of these
        return out

    def write_code(self, filename, code):
        """Save an experiment script into the workspace."""
        if os.path.sep in filename or filename.startswith("."):
            return {"error": "filename must be a bare name, e.g. 'exp.py'"}
        path = os.path.join(self.exp_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        return {"wrote": filename, "bytes": len(code)}

    def run_experiment(self, filename, seed=0, timeout=1800):
        """ACTUALLY run a training script and return its real metrics, logging
        provenance. The script is executed as a SEPARATE process so a crash,
        hang, or memory blow-up can't take the agent down.

        Contract with the generated script:
          * it receives the seed as its first CLI arg (sys.argv[1])
          * it prints its metrics on one line:  RESULT {"final_test_accuracy": ...}

        NOTE: this runs model-written code. Fine locally; sandbox it (e.g. Docker)
        before running untrusted scripts anywhere that matters.

        The timeout is generous on purpose. Grokking only shows up after ~10k
        steps, and a 25k-step run measured past 600s even on a GPU (the model is
        too small to saturate one, so it pays launch overhead 25k times). At 600s
        every run was killed mid-training and logged nothing, which the skeptic
        correctly read as "no evidence" — so a tight timeout here doesn't save
        time, it just produces unfalsifiable runs.
        """
        path = os.path.abspath(os.path.join(self.exp_dir, filename))
        if not os.path.isfile(path):
            return {"error": f"no experiment '{filename}' — write_code it first"}

        # Pin the EXACT code that produced this number (real reproducibility).
        with open(path, "rb") as f:
            code_version = hashlib.sha256(f.read()).hexdigest()[:12]

        # Absolute script path so cwd can't distort it; run IN the experiments
        # dir so the script's own relative file reads/writes land there.
        started = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, path, str(seed)],
                capture_output=True, text=True, timeout=timeout,
                cwd=os.path.abspath(self.exp_dir))
        except subprocess.TimeoutExpired:
            return {"error": f"experiment timed out after {timeout}s", "seed": seed}
        elapsed = round(time.time() - started, 1)

        if proc.returncode != 0:                       # the script errored out
            tail = (proc.stderr or proc.stdout)[-800:]
            return {"error": f"experiment crashed (exit {proc.returncode})",
                    "seed": seed, "stderr_tail": tail}

        metrics = _parse_result_line(proc.stdout)      # read the agreed line
        if metrics is None:
            return {"error": "no valid RESULT line in output — the script must "
                             "print: RESULT {\"final_test_accuracy\": <float>, ...}",
                    "seed": seed, "stdout_tail": proc.stdout[-800:]}

        # A run with no real held-out test number teaches the skeptic nothing —
        # reject it instead of logging a blank (None) row that pollutes evidence.
        acc = metrics.get("final_test_accuracy")
        if not isinstance(acc, (int, float)) or isinstance(acc, bool):
            return {"error": "RESULT line has no numeric 'final_test_accuracy' — "
                             "report a real held-out test accuracy (0.0-1.0)",
                    "seed": seed, "got_metrics": metrics}

        # The curve must be SELF-DESCRIBING. Bare [step, a, b] triples cost a
        # real verdict once: the skeptic read column 2 as TEST accuracy, saw
        # "test 0.93 while train 0.003", and called data leakage on a run that
        # was in fact grokking textbook-perfectly. Named keys can't be misread.
        curve = metrics.get("curve")
        if curve is not None:
            if not isinstance(curve, list) or not all(isinstance(pt, dict) for pt in curve):
                return {"error": "'curve' must be a list of OBJECTS with named keys, "
                                 "not bare arrays — e.g. [{\"step\": 600, "
                                 "\"train_acc\": 1.0, \"test_acc\": 0.0108}]. "
                                 "Unlabeled columns get read in the wrong order.",
                        "seed": seed}

        # Without the step budget, "settings match the paper" can never pass —
        # the reviewer can only ever answer "unverifiable".
        settings = metrics.get("settings", {})
        if not isinstance(settings, dict) or not isinstance(settings.get("steps"), int):
            return {"error": "settings must include an integer 'steps' — the step "
                             "budget actually trained — so it can be compared "
                             "against the paper's. Also report lr and weight decay.",
                    "seed": seed, "got_settings": settings}

        # Audit for an answer leak BEFORE the number is believed. This runs on
        # every result, cannot be skipped, and goes into provenance so the
        # skeptic judges the same warnings the builder was handed.
        leaks = _leakage_audit(curve, settings)

        result_id = f"{filename}:seed{seed}"
        reported = {k: v for k, v in metrics.items() if k != "settings"}
        reported["leakage_warnings"] = leaks
        self.ledger.log_provenance(
            result_id, "final_test_accuracy", acc,
            code_version, seed, settings, reported=reported)
        out = {"result_id": result_id, "seed": seed, "elapsed_s": elapsed,
               "code_version": code_version, **metrics}
        if leaks:
            out["leakage_warnings"] = leaks
            out["ACTION_REQUIRED"] = ("This result is not trustworthy until the "
                                      "warnings above are explained or fixed. Do "
                                      "not claim a reproduction from it as is.")
        return out

    def update_ledger(self, hypothesis_id, claim=None, confidence=None,
                      status=None, evidence=None):
        """Write/update a BELIEF in the hypothesis ledger."""
        h = self.ledger.set_hypothesis(hypothesis_id, claim, confidence, status, evidence)
        return {"hypothesis_id": hypothesis_id, "now": h}

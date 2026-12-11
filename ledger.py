"""The project's MEMORY — the two notebooks that live OUTSIDE the agents.

Nothing important is kept in an LLM's head. Beliefs go in the hypothesis
ledger; every number goes in the provenance log. Both are plain JSON files,
so a days-long run can crash, resume, and never lose track of what it knows.
"""
import json, os


class Ledger:
    def __init__(self, workspace):
        self.workspace = workspace
        os.makedirs(workspace, exist_ok=True)
        self.hyp_path  = os.path.join(workspace, "hypotheses.json")
        self.prov_path = os.path.join(workspace, "provenance.json")
        self.hypotheses = self._load(self.hyp_path, {})
        self.provenance = self._load(self.prov_path, [])

    def _load(self, path, default):
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f)
        return default

    def _save(self):
        with open(self.hyp_path, "w")  as f: json.dump(self.hypotheses, f, indent=2)
        with open(self.prov_path, "w") as f: json.dump(self.provenance, f, indent=2)

    # ---- beliefs: what the agent currently thinks, and how sure it is ----
    def set_hypothesis(self, hid, claim=None, confidence=None, status=None, evidence=None):
        h = self.hypotheses.setdefault(hid, {
            "claim": "", "confidence": "none", "status": "untested", "evidence": []})
        if claim      is not None: h["claim"] = claim
        if confidence is not None: h["confidence"] = confidence
        if status     is not None: h["status"] = status
        if evidence   is not None: h["evidence"] = evidence
        self._save()
        return h

    # ---- provenance: every number, stamped with exactly how it was made ----
    def log_provenance(self, result_id, metric, value, code_version, seed,
                       settings, reported=None):
        """Record one number. Re-running the SAME code on the SAME seed is a
        reproducibility CHECK, not a new data point — appending it again made 6
        rows out of 3 real seeds, and the skeptic correctly called the log
        padded. So fold a repeat into the row it repeats: bump `runs` to keep
        the confirmation, and if the value actually CHANGED under identical
        code and seed, flag it — that is genuine nondeterminism and is exactly
        what a reproduction agent exists to catch.
        """
        for p in self.provenance:
            if (p["result_id"] == result_id and p["metric"] == metric
                    and p["code_version"] == code_version):
                p["runs"] = p.get("runs", 1) + 1
                if p["value"] != value:
                    p.setdefault("values_seen", [p["value"]]).append(value)
                    p["nondeterministic"] = True
                self._save()
                return p
        self.provenance.append({
            "result_id": result_id, "metric": metric, "value": value,
            "code_version": code_version, "seed": seed, "settings": settings,
            "reported": reported or {},    # the full metrics the run printed
            "runs": 1})
        self._save()

    def seeds_for(self, metric="final_test_accuracy"):
        """How many distinct seeds have produced this metric — the skeptic uses
        this to catch 'you only ran it once' claims."""
        return sorted({p["seed"] for p in self.provenance if p["metric"] == metric})

    def results(self, metric="final_test_accuracy"):
        """The ACTUAL recorded value per run — what the skeptic must judge, so
        its verdict rests on the logged data, not the builder's self-report.

        code_version and settings ride along because leaving them out made the
        skeptic guess, and it guessed wrong:
          * with no hash it cannot tell a RERUN of one script from a run of a
            DIFFERENT script. Two seed-0 rows with jump_step 2500 and 6000 came
            from two different scripts, but it read them as one seed refusing to
            reproduce, and concluded the seed wasn't controlling the run.
          * with no settings it cannot compare lr / weight decay / steps against
            the paper, so checklist item 5 can never pass — it can only report
            that it was unverifiable.
        """
        return [{"seed": p["seed"], "value": p["value"],
                 "code_version": p["code_version"],
                 "runs": p.get("runs", 1),          # 2+ = confirmed, not padded
                 "nondeterministic": p.get("nondeterministic", False),
                 "settings": p.get("settings", {}),
                 "reported": p.get("reported", {})}
                for p in self.provenance if p["metric"] == metric]

    def summary(self):
        return {"hypotheses": self.hypotheses,
                "provenance_count": len(self.provenance),
                "seeds_seen": self.seeds_for(),
                "results": self.results()}   # the real numbers, not just a count

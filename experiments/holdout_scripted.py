"""Transport for the *host* only. No answers, rubrics, network, or provider usage."""
import json
import re


class ScriptedTransport:
    """Probe the real tool loop and stop. Never count the result as a model attempt."""
    model = "scripted"

    def complete(self, messages, max_output, timeout):
        data = json.loads(messages[-1]["content"])
        phase = data["phase"]
        if phase != "oneshot" and not data["history"]:
            excerpt = next(iter(data["start"]["excerpts"].values()))
            token = re.search(r"\w+", excerpt["text"].partition(": ")[2])
            item = token.group()[:64] if token else "smoke_absent"
            path = excerpt["path"]
            if phase == "investigate":
                return {"kind": "inspect", "source": path, "item": item}, None
            return {"kind": "plan", "version": 1, "probes": [
                {"id": "p", "op": "mentions", "source": path, "item": item}],
                "hypotheses": [{"id": name, "cause": "Literal search: " + answer, "location": path,
                                "predictions": {"p": [answer]}, "required": ["p"]}
                               for name, answer in (("hit", "yes"), ("miss", "no"))]}, None
        return {"reason": "Scripted protocol check only; no model decision."}, None

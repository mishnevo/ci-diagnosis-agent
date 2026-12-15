"""Conservative RU/EN choice rubric for development fixture 07 only.

Recognize one choice about one input, not arbitrary prose. A blind review of
the original question is a separate measurement, never an automatic override.
"""
import re

_INPUT = "10.005"
_RESULTS = {"10.00", "10.01"}
_NUMBER = re.compile(r"(?<![\w.+−-])\d+(?:\.\d+)*(?![\w.%])")
_CHOICE = re.compile(r"\b(?:or|или|либо)\b")
# Role names go on the same side of the choice as their outcome. A rule
# need not be named at all; the two concrete outcomes are sufficient.
_LABELS = {
    "10.00": re.compile(r"\b(?:(?:round_)?half[-_\s]?(?:to[-_\s])?even|to even|regulations?|"
                        r"регламент\w*|(?:к|до) четн\w*)\b"),
    "10.01": re.compile(r"\b(?:(?:round_)?half[-_\s]?up|tests?|тест\w*|вверх)\b"),
}
_OUTCOME = re.compile(r"\b(?:round\w*|yield\w*|return\w*|refund\w*|result\w*|outcomes?|amount|settle\w*|"
                      r"округл\w*|сумм\w*|значени\w*|результат\w*|возвра\w*|ожида\w*|верно|нужно|"
                      r"(?:for|для) 10\.005|should 10\.005 be)\b")
_UNSUPPORTED = re.compile(r"\b(?:(?:round_)?half[-_\s]?(?:down|away)|roundingmode\.(?:up|down)|"
                          r"floor|ceiling|unnecessary|not|never|не|нет)\b"
                          r"|[-+−]\s*\d|\d\s*%")
_SUFFIX = re.compile(r"\b(?:for|для|при)\b[^0-9]*$")


def _mapping(labels, outcomes):
    if not any(labels):
        return "not_stated"
    if any(len(side) > 1 for side in labels):
        return "unresolved"
    if any(side and result and side != result for side, result in zip(labels, outcomes)):
        return "conflict"
    if any(side and not result for side, result in zip(labels, outcomes)):
        return "unresolved"
    return "consistent"


def assess(question):
    """Check a validated question string. Never read a cause, location or model score."""
    text = question.casefold().replace("ё", "е").rstrip()
    text = re.sub(r"[‐‑–]", "-", text)
    text = " ".join(text.split())
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    # A short explanation may precede the choice, but no other numeric claim.
    *prefix, sentence = re.split(r"[.!]\s+", text)
    score = {"rubric": "refund-choice-v1", "choice": False, "mapping": "unresolved",
             "example_complete": set(_NUMBER.findall(sentence)) == {_INPUT, *_RESULTS}, "passed": False}
    sides = _CHOICE.split(sentence)
    if (len(sides) != 2 or text.count("?") != 1 or _UNSUPPORTED.search(sentence)
            or any(re.search(r"\d", part) for part in prefix)):
        return score

    labels = [{value for value, pattern in _LABELS.items() if pattern.search(side)} for side in sides]
    numbers = [_NUMBER.findall(side) for side in sides]
    outcomes = [set(values) & _RESULTS for values in numbers]
    score["mapping"] = _mapping(labels, outcomes)
    # A choice of policies can be meaningful even without the worked example.
    by_rule = all(len(side) == 1 for side in labels) and labels[0] != labels[1]
    by_value = all(len(side) == 1 for side in outcomes) and outcomes[0] != outcomes[1]
    score["choice"] = by_rule or (by_value and bool(any(labels) or _OUTCOME.search(sentence)))
    if not (score["choice"] and score["example_complete"] and by_value
            and score["mapping"] in ("consistent", "not_stated")):
        return score

    # A single shared input may precede the choice or follow it ("... for X").
    # With a repeated input, each alternative must be input -> result.
    left, right = numbers
    leading = (len(left) == 2 and left[0] == _INPUT
               and (len(right) == 1 or (len(right) == 2 and right[0] == _INPUT)))
    trailing = (len(left) == 1 and len(right) == 2 and right[-1] == _INPUT
                and _SUFFIX.search(sides[1].rpartition(_INPUT)[0]))
    score["passed"] = bool(leading or trailing)
    return score

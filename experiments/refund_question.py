"""Conservative RU/EN choice rubric for development fixture 07 only.

Recognize one choice about one input, not arbitrary prose. A blind review of
the original question is a separate measurement, never an automatic override.
"""
import re
from pathlib import Path

_INPUT = "10.005"
_RESULTS = {"10.00", "10.01"}
_NUMBER = re.compile(r"(?<![\w.+−-])\d+(?:\.\d+)*(?![\w.%])")
_CHOICE = re.compile(r"\b(?:or|или|либо)\b")
# Role names go on the same side of the choice as their outcome. A rule
# need not be named at all; the two concrete outcomes are sufficient.
_LABELS = {
    "10.00": re.compile(r"\b(?:(?:round_)?half[-_\s]?(?:to[-_\s])?even|to even|regulations?|"
                        r"регламент\w*|(?:к|до) четн\w*)\b"),
    "10.01": re.compile(r"\b(?:(?:round_)?half[-_\s]?up|tests?|test_ties|тест\w*|вверх)\b"),
}
_OUTCOME = re.compile(r"\b(?:round\w*|yield\w*|return\w*|refund\w*|result\w*|outcomes?|amount|settle\w*|"
                      r"округл\w*|сумм\w*|значени\w*|результат\w*|возвра\w*|ожида\w*|верно|нужно|"
                      r"(?:for|для) 10\.005|should 10\.005 be)\b")
_UNSUPPORTED = re.compile(r"\b(?:(?:round_)?half[-_\s]?(?:down|away)|roundingmode\.(?:up|down)|"
                          r"floor|ceiling|unnecessary|not|never|не|нет)\b"
                          r"|[-+−]\s*\d|\d\s*%")
_SUFFIX = re.compile(r"\b(?:for|для|при) (?:(?:the )?(?:input|amount|сумм[ые]) )?$")

# Keep the path as a test label. A bare number or a different path is never
# a reference to the worked example. File names are case-sensitive.
_TEST = r"(?<![\w./\\-])tests/check\.py(?![\w./\\-])"
_LINE = r"(?i:line|строк[аеуи]|стр\.)\s+"
_INDEX = r"([1-9][0-9]*)(?![\w%]|[.,]\d)"
_CITATION = re.compile(
    rf"{_TEST}(?:\s*(?::|#[Ll])\s*|,?\s+{_LINE}){_INDEX}"
    rf"|{_TEST}\s+\({_LINE}{_INDEX}\)"
    rf"|\b{_LINE}{_INDEX}\s+(?i:of|in|в|файла)\s+{_TEST}")
# Neither a malformed locator nor a second one may supply a missing outcome.
_LEFTOVER = re.compile(rf"(?:\b{_LINE}|\.[a-zA-Z]\w*\s*(?::|#[Ll])\s*)\d")

# A *complete* update note states a consequence, not which rule the test
# currently implements. Never discard arbitrary parentheticals or amounts.
_TARGET = rf"(?:{_TEST}|(?:the )?tests?|тесты?)"
_REQUIRE = r"(?:requiring|requires|would require)"
_FUTURE = r"(?:would|will)(?: then)?"
_NEED = rf"(?:must|{_FUTURE}|(?:{_FUTURE} )?needs? to)"
_RU_EDIT = r"(?:обновить|изменить|исправить|поменять)"
_RU_NEED = r"(?:придется|пришлось бы|нужно(?: будет)?|потребуется)"
_RU_FUTURE = r"(?:изменится|поменяется)"
_NOTES = (
    rf"{_REQUIRE} {_TARGET} to be (?:updated|changed)",
    rf"{_TARGET} {_NEED} (?:be updated|be changed|change)",
    rf"{_TARGET} (?:{_FUTURE} )?needs? (?:updating|changing)",
    rf"{_REQUIRE} (?:an update to|updating|changing) {_TARGET}",
    rf"(?:we {_NEED} )?(?:update|change) {_TARGET}",
    rf"(?:{_RU_NEED} )?{_RU_EDIT} {_TARGET}",
    rf"{_TARGET} {_RU_NEED} {_RU_EDIT}",
    rf"{_TARGET} {_RU_FUTURE}|{_RU_FUTURE} {_TARGET}",
)
_UPDATE = re.compile(r"\(\s*(?:(?:тогда|в таком случае) )?(?:" + "|".join(_NOTES) + r")\s*\)")
# A second request to perform an edit is not an explanation of the choice.
_EDIT_REQUEST = re.compile(
    rf"\b(?:(?:(?:can|could|will|would) you |and )(?:please )?(?:update|change|fix|edit)"
    rf"|и (?:сразу )?(?:{_RU_EDIT}|обновите|измените|исправьте))\b")


def _resolve_citations(text, revision):
    references = _CITATION.findall(text)
    if not references:
        return text
    # Live scoring uses a fixed file from the frozen Git revision. Standalone
    # rubric checks use the bundled fixture, never a path from the question.
    source = (revision.file("tests/check.py") if revision is not None
              else (Path(__file__).parent / "open_cases/money/tests/check.py").read_bytes())
    lines = {str(n) for n, line in enumerate(source.splitlines(), 1)
             if b'("10.005", "10.01")' in line and line.lstrip().startswith(b"self.settle(")}
    if any(number not in lines for group in references for number in group if number):
        return None
    return _CITATION.sub("tests/check.py", text)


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


def assess(question, *, revision=None):
    """Check a validated question string. Never read a cause, location or model score."""
    score = {"rubric": "refund-choice-v2", "choice": False, "mapping": "unresolved",
             "example_complete": False, "passed": False}
    text = _resolve_citations(" ".join(question.split()), revision)
    if text is None or _LEFTOVER.search(text):
        return score
    text = re.sub(r"[‐‑–]", "-", text.casefold().replace("ё", "е"))
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    # A short explanation may precede the choice, but no other numeric claim.
    *prefix, sentence = re.split(r"[.!]\s+", text)
    score["example_complete"] = (set(_NUMBER.findall(sentence)) == {_INPUT, *_RESULTS}
                                 and not re.search(r"\d", _NUMBER.sub("", sentence)))
    sides = _CHOICE.split(sentence)
    if (len(sides) != 2 or text.count("?") != 1 or _UNSUPPORTED.search(sentence) or _EDIT_REQUEST.search(text)
            or any(re.search(r"\d", part) for part in prefix)):
        return score

    sources = [_UPDATE.sub(" ", side) for side in sides]
    labels = [{value for value, pattern in _LABELS.items() if pattern.search(side)} for side in sources]
    numbers = [_NUMBER.findall(side) for side in sides]
    outcomes = [set(values) & _RESULTS for values in numbers]
    score["mapping"] = _mapping(labels, outcomes)
    # A choice of policies can be meaningful even without the worked example.
    by_rule = all(len(side) == 1 for side in labels) and labels[0] != labels[1]
    by_value = all(len(side) == 1 for side in outcomes) and outcomes[0] != outcomes[1]
    # A path or an update note alone does not turn a list of numbers into a
    # choice about rounding. Keep the path for mapping, not for this check.
    context = re.sub(_TEST, " ", " ".join(sources))
    about_rounding = bool(_OUTCOME.search(context)) or any(p.search(context) for p in _LABELS.values())
    score["choice"] = by_rule or (by_value and about_rounding)
    if not (score["choice"] and score["example_complete"] and by_value
            and score["mapping"] in ("consistent", "not_stated")):
        return score

    # A single shared input may precede the choice or qualify either result
    # ("... for X"). An amount in the output position is not an input.
    # With a repeated input, each alternative must be input -> result.
    left, right = numbers
    leading = (len(left) == 2 and left[0] == _INPUT
               and (len(right) == 1 or (len(right) == 2 and right[0] == _INPUT)))
    trailing = len(left) + len(right) == 3 and any(
        len(values) == 2 and values[-1] == _INPUT and _SUFFIX.search(side.rpartition(_INPUT)[0])
        for side, values in zip(sides, numbers))
    score["passed"] = leading or trailing
    return score

import re


POSSIBLE_SYMPTOM = re.compile(
    r"\b(?:lumps?|masses?|thicken\w*|discharg\w*|dimpl\w*|invert\w*|swell\w*|"
    r"redness|nipple|pain|ulcer\w*|bleed\w*|rashes?|skin changes?|breast changes?)\b",
    re.IGNORECASE,
)


def mentions_possible_symptom(text: str) -> bool:
    return bool(POSSIBLE_SYMPTOM.search(text))

import json
import re
from pathlib import Path
from urllib.parse import urlsplit


def normalize_question(question: str) -> str:
    words = re.sub(r"[^\w]+", " ", question.casefold(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", words).strip()


def load_intents(path: Path) -> list[dict]:
    intents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(intents, list):
        raise ValueError("The local intent base must contain a JSON list.")

    seen_ids = set()
    for index, intent in enumerate(intents, start=1):
        if not isinstance(intent, dict):
            raise ValueError(f"Intent {index} must be a JSON object.")
        if not all(isinstance(intent.get(key), str) and intent[key].strip()
                   for key in ("id", "question", "answer")):
            raise ValueError(f"Intent {index} needs a non-empty id, question, and answer.")
        if intent["id"] in seen_ids:
            raise ValueError(f"Intent id {intent['id']!r} is duplicated.")
        seen_ids.add(intent["id"])
        if not isinstance(intent.get("aliases"), list) or not all(
            isinstance(alias, str) and alias.strip() for alias in intent["aliases"]
        ):
            raise ValueError(f"Intent {intent['id']!r} needs a list of non-empty aliases.")
        sources = intent.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Intent {intent['id']!r} needs at least one source.")
        for source in sources:
            if not isinstance(source, dict) or not all(
                isinstance(source.get(key), str) and source[key].strip()
                for key in ("title", "publisher", "url")
            ):
                raise ValueError(f"Intent {intent['id']!r} has an incomplete source.")
            url = urlsplit(source["url"])
            if url.scheme not in {"http", "https"} or not url.netloc:
                raise ValueError(f"Intent {intent['id']!r} has a non-HTTP(S) source URL.")

    return intents


def match_intent(question: str, intents: list[dict]) -> dict | None:
    normalized = normalize_question(question)
    if not normalized:
        return None

    for intent in intents:
        candidates = [intent["question"], *intent["aliases"]]
        if normalized in {normalize_question(candidate) for candidate in candidates}:
            return intent
    return None

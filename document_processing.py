import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[^\S\n]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Chunk size must be positive and larger than the overlap.")

    text = clean_text(text)
    chunks = []
    start = 0
    while start < len(text):
        hard_end = min(start + max_chars, len(text))
        end = hard_end
        if hard_end < len(text):
            minimum_boundary = start + max_chars // 2
            boundaries = [
                text.rfind(". ", minimum_boundary, hard_end),
                text.rfind("\n", minimum_boundary, hard_end),
                text.rfind(" ", minimum_boundary, hard_end),
            ]
            boundary = max(boundaries)
            if boundary >= minimum_boundary:
                end = boundary + (1 if text[boundary] == "\n" else 0)

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)

    return chunks


def _is_http_url(value: str) -> bool:
    parsed = urlsplit(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _json_records(data: object, filename: str) -> list[dict[str, str]]:
    if isinstance(data, dict) and "documents" in data:
        data = data["documents"]
    records = data if isinstance(data, list) else [data]
    if not records:
        raise ValueError("The JSON file contains no documents.")

    parsed_records = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"JSON document {index} must be an object.")

        text = clean_text(str(record.get("text") or record.get("content") or ""))
        if not text:
            raise ValueError(f"JSON document {index} is missing non-empty text or content.")

        raw_urls = record.get("reference_urls", [])
        if isinstance(raw_urls, str):
            raw_urls = [raw_urls]
        if not isinstance(raw_urls, list) or not all(isinstance(url, str) for url in raw_urls):
            raise ValueError(f"JSON document {index} reference_urls must be a list of URLs.")
        if any(not _is_http_url(url) for url in raw_urls):
            raise ValueError(f"JSON document {index} contains a reference that is not an HTTP(S) URL.")

        parsed_records.append({
            "title": clean_text(str(record.get("title") or Path(filename).stem)),
            "section": clean_text(str(record.get("section") or "Uploaded content")),
            "publisher": clean_text(str(record.get("publisher") or "User-provided document")),
            "doc_type": clean_text(str(record.get("doc_type") or "Uploaded document")),
            "year": clean_text(str(record.get("year") or "")),
            "text": text,
            "reference_urls": json.dumps(raw_urls, ensure_ascii=False),
        })

    return parsed_records


def parse_document(filename: str, contents: bytes) -> list[dict[str, str]]:
    suffix = Path(filename).suffix.lower()
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("File must be valid UTF-8 text.") from error

    if suffix == ".txt":
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("The text file is empty.")
        return [{
            "title": Path(filename).stem,
            "section": "Uploaded content",
            "publisher": "User-provided document",
            "doc_type": "Text file",
            "year": "",
            "text": cleaned,
            "reference_urls": "[]",
        }]
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON: {error.msg}.") from error
        return _json_records(data, filename)
    raise ValueError("Only .txt and .json files are supported.")

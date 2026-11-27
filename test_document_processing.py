import json
import unittest

from document_processing import chunk_text, clean_text, parse_document


class DocumentProcessingTests(unittest.TestCase):
    def test_clean_text_removes_control_characters_and_normalizes_whitespace(self):
        self.assertEqual(clean_text("  A\u0000  breast\r\n\r\n\r\nhealth  "), "A breast\n\nhealth")

    def test_chunk_text_respects_size_and_overlaps_adjacent_chunks(self):
        text = " ".join(f"sentence{i}." for i in range(80))
        chunks = chunk_text(text, max_chars=120, overlap=20)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        self.assertTrue(any(
            set(left.split()) & set(right.split())
            for left, right in zip(chunks, chunks[1:])
        ))
        reconstructed = chunks[0]
        for chunk in chunks[1:]:
            overlap = max(
                size for size in range(min(len(reconstructed), len(chunk)), 0, -1)
                if reconstructed.endswith(chunk[:size])
            )
            reconstructed += chunk[overlap:]
        self.assertEqual(reconstructed, text)

    def test_parse_text_file_cleans_content(self):
        records = parse_document("guide.txt", b"  First line.\r\n\r\nSecond line. ")

        self.assertEqual(records[0]["title"], "guide")
        self.assertEqual(records[0]["text"], "First line.\n\nSecond line.")

    def test_parse_json_accepts_single_and_multiple_documents(self):
        single = {"title": "Signs", "content": "A useful passage.", "reference_urls": ["https://example.org"]}
        records = parse_document("guide.json", json.dumps({"documents": [single]}).encode())

        self.assertEqual(records[0]["title"], "Signs")
        self.assertEqual(json.loads(records[0]["reference_urls"]), ["https://example.org"])

    def test_parse_json_rejects_non_http_references(self):
        data = {"text": "A passage.", "reference_urls": ["javascript:alert(1)"]}

        with self.assertRaisesRegex(ValueError, "HTTP"):
            parse_document("guide.json", json.dumps(data).encode())

    def test_parse_json_rejects_empty_documents(self):
        with self.assertRaisesRegex(ValueError, "no documents"):
            parse_document("guide.json", b"[]")


if __name__ == "__main__":
    unittest.main()

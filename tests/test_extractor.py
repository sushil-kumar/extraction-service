import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.extractor import extract_fields_from_bytes


class ExtractorMergeTests(unittest.TestCase):
    def test_ollama_overwrites_regex_fields_and_keeps_regex_only_fields(self):
        regex_result = {
            "extracted_fields": {
                "candidate_name": "Incorrect OCR Name",
                "gender": "Female",
            },
            "confidence": {
                "candidate_name": 0.8,
                "gender": 0.9,
            },
        }
        llm_result = {
            "extracted_fields": {"candidate_name": "Tanvi Kailas Wasade"},
            "confidence": {"candidate_name": 0.6},
        }

        with patch("app.extractor.get_document_text", return_value="Clear document with readable text"), patch(
            "app.extractor.extract_with_rules", return_value=regex_result
        ), patch("app.extractor.settings.llm_provider", "ollama"), patch(
            "app.extractor.settings.enable_llm_fallback", True
        ), patch(
            "app.ollama_extractor.extract_with_ollama",
            new=AsyncMock(return_value=llm_result),
        ):
            result = asyncio.run(extract_fields_from_bytes(b"document-image", "image/png"))

        self.assertEqual(result["extracted_fields"]["candidate_name"], "Tanvi Kailas Wasade")
        self.assertEqual(result["confidence"]["candidate_name"], 0.6)
        self.assertEqual(result["extracted_fields"]["gender"], "Female")
        self.assertEqual(result["confidence"]["gender"], 0.9)


if __name__ == "__main__":
    unittest.main()

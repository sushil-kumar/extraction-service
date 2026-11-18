import asyncio
import json
import unittest
from unittest.mock import patch

from app.ollama_extractor import extract_with_ollama


class OllamaExtractorTests(unittest.TestCase):
    def test_sends_extracted_document_text_with_image(self):
        response = {"message": {"content": json.dumps({"fields": []})}}
        document_text = "Text from page one.\n\nText from page two."

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    document_text,
                    b"document-image",
                    "image/png",
                    {"candidate_name": "Name on the document"},
                    "subject_wise_marks",
                )
            )

        message = chat.call_args.kwargs["messages"][0]
        self.assertIn(document_text, message["content"])
        self.assertEqual(message["images"], [b"document-image"])


if __name__ == "__main__":
    unittest.main()

import asyncio
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from app.ollama_extractor import (
    ExtractionError,
    _build_system_prompt,
    extract_with_ollama,
)


def make_image_bytes(width, height):
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, format="PNG")
    return output.getvalue()


class OllamaExtractorTests(unittest.TestCase):
    def test_aadhaar_prompt_omits_unrelated_document_rules(self):
        prompt = _build_system_prompt(
            "Government of India\nAadhaar\nUnique Identification Authority of India",
            "subject_wise_marks",
        )

        self.assertIn("Aadhaar-specific rules", prompt)
        self.assertNotIn("Marksheet-specific rules", prompt)
        self.assertNotIn("PAN-specific rules", prompt)

    def test_aadhaar_request_omits_marksheet_array_instruction(self):
        response = {"message": {"content": json.dumps({"fields": []})}}
        image_bytes = make_image_bytes(64, 64)

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    "Aadhaar\nUnique Identification Authority of India",
                    image_bytes,
                    "image/png",
                    {"candidate_name": "Name on the document"},
                    "subject_wise_marks",
                )
            )

        prompt = chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("Aadhaar-specific rules", prompt)
        self.assertNotIn("IMPORTANT — subject-wise marks", prompt)

    def test_marksheet_prompt_includes_marks_rules(self):
        prompt = _build_system_prompt(
            "Statement of Marks\nSubject-wise marks\nTotal Marks",
            "subject_wise_marks",
        )

        self.assertIn("Marksheet-specific rules", prompt)
        self.assertNotIn("Aadhaar-specific rules", prompt)
        self.assertNotIn("{", prompt)

    def test_pan_prompt_includes_only_pan_specific_rules(self):
        prompt = _build_system_prompt("Permanent Account Number Card", "subject_wise_marks")

        self.assertIn("PAN-specific rules", prompt)
        self.assertNotIn("Marksheet-specific rules", prompt)
        self.assertNotIn("Aadhaar-specific rules", prompt)

    def test_image_only_student_extraction_uses_generic_prompt(self):
        prompt = _build_system_prompt("", "subject_wise_marks")

        self.assertNotIn("Marksheet-specific rules", prompt)

    def test_unknown_document_uses_generic_prompt(self):
        prompt = _build_system_prompt("Unrecognized document contents", "subject_wise_marks")

        self.assertIn("Only include fields you can actually find explicit evidence", prompt)
        self.assertNotIn("Marksheet-specific rules", prompt)
        self.assertNotIn("Aadhaar-specific rules", prompt)

    def test_resizes_large_image_before_sending_with_ocr_text(self):
        response = {"message": {"content": json.dumps({"fields": []})}}
        document_text = "Text from page one.\n\nText from page two."
        image_bytes = make_image_bytes(2560, 1280)

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    document_text,
                    image_bytes,
                    "image/png",
                    {"candidate_name": "Name on the document"},
                    "subject_wise_marks",
                )
            )

        message = chat.call_args.kwargs["messages"][0]
        self.assertIn(document_text, message["content"])
        self.assertFalse(chat.call_args.kwargs["think"])
        with Image.open(io.BytesIO(message["images"][0])) as sent_image:
            self.assertEqual(sent_image.size, (1280, 640))

    def test_does_not_upscale_small_image(self):
        response = {"message": {"content": json.dumps({"fields": []})}}
        image_bytes = make_image_bytes(800, 600)

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    "OCR text",
                    image_bytes,
                    "image/png",
                    {"candidate_name": "Name on the document"},
                    "subject_wise_marks",
                )
            )

        message = chat.call_args.kwargs["messages"][0]
        self.assertEqual(message["images"], [image_bytes])

    def test_empty_model_content_raises_with_response_metadata(self):
        response = {
            "message": {"content": "", "thinking": "internal trace"},
            "done_reason": "length",
            "eval_count": 2048,
            "total_duration": 739_000_000_000,
        }
        image_bytes = make_image_bytes(64, 64)

        with patch("app.ollama_extractor.settings.ollama_model", "qwen3-vl:4b"):
            with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
                with self.assertRaisesRegex(
                    ExtractionError, "Qwen3-VL requires Ollama 0.12.7 or newer"
                ):
                    asyncio.run(
                        extract_with_ollama(
                            "OCR text",
                            image_bytes,
                            "image/png",
                            {"candidate_name": "Name on the document"},
                            "subject_wise_marks",
                        )
                    )

        self.assertFalse(chat.call_args.kwargs["think"])


if __name__ == "__main__":
    unittest.main()

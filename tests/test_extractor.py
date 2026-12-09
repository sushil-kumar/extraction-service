import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.extractor import extract_fields_from_bytes


class ExtractorMergeTests(unittest.TestCase):
    def test_document_type_is_forwarded_to_ollama(self):
        llm_result = {"extracted_fields": {}, "confidence": {}}

        with patch(
            "app.extractor.get_document_text_with_source",
            return_value=("OCR text", "ocr"),
        ), patch(
            "app.extractor.extract_with_rules",
            return_value={"extracted_fields": {}, "confidence": {}},
        ), patch("app.extractor.settings.llm_provider", "ollama"), patch(
            "app.extractor.settings.enable_llm_fallback", True
        ), patch(
            "app.ollama_extractor.extract_with_ollama",
            new=AsyncMock(return_value=llm_result),
        ) as ollama:
            asyncio.run(
                extract_fields_from_bytes(
                    b"document-image",
                    "image/png",
                    document_type="pan_card",
                )
            )

        self.assertEqual(ollama.await_args.kwargs["document_type"], "pan_card")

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

        with patch(
            "app.extractor.get_document_text_with_source",
            return_value=("Clear document with readable text", "ocr"),
        ), patch(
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

    def test_ollama_skips_pdf_image_for_rich_native_text(self):
        rich_text = " ".join(
            ["Candidate name date of birth issuing authority document number address"] * 4
        )
        llm_result = {"extracted_fields": {}, "confidence": {}}

        with patch(
            "app.extractor.get_document_text_with_source",
            return_value=(rich_text, "native_pdf"),
        ), patch(
            "app.extractor.extract_with_rules",
            return_value={"extracted_fields": {}, "confidence": {}},
        ), patch(
            "app.extractor.pdf_to_image_bytes"
        ) as render_pdf, patch(
            "app.extractor.settings.llm_provider", "ollama"
        ), patch(
            "app.extractor.settings.enable_llm_fallback", True
        ), patch(
            "app.ollama_extractor.extract_with_ollama",
            new=AsyncMock(return_value=llm_result),
        ) as ollama:
            asyncio.run(extract_fields_from_bytes(b"pdf-bytes", "application/pdf"))

        render_pdf.assert_not_called()
        self.assertIsNone(ollama.await_args.args[1])
        self.assertIsNone(ollama.await_args.args[2])

    def test_ollama_keeps_pdf_image_for_weak_or_ocr_text(self):
        llm_result = {"extracted_fields": {}, "confidence": {}}

        for text, source in (
            ("Short native text", "native_pdf"),
            ("Readable text extracted by OCR from scanned pages", "ocr"),
        ):
            with self.subTest(source=source), patch(
                "app.extractor.get_document_text_with_source",
                return_value=(text, source),
            ), patch(
                "app.extractor.extract_with_rules",
                return_value={"extracted_fields": {}, "confidence": {}},
            ), patch(
                "app.extractor.pdf_to_image_bytes", return_value=b"rendered-image"
            ) as render_pdf, patch(
                "app.extractor.settings.llm_provider", "ollama"
            ), patch(
                "app.extractor.settings.enable_llm_fallback", True
            ), patch(
                "app.ollama_extractor.extract_with_ollama",
                new=AsyncMock(return_value=llm_result),
            ) as ollama:
                asyncio.run(extract_fields_from_bytes(b"pdf-bytes", "application/pdf"))

            render_pdf.assert_called_once_with(b"pdf-bytes")
            self.assertEqual(ollama.await_args.args[1], b"rendered-image")
            self.assertEqual(ollama.await_args.args[2], "image/png")


if __name__ == "__main__":
    unittest.main()

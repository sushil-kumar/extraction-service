import asyncio
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from app.schemas.college_establishment import COLLEGE_ESTABLISHMENT_SCHEMA
from app.schemas.student_documents import MASTER_SCHEMA
from app.ollama_extractor import (
    ExtractionError,
    _build_system_prompt,
    _get_num_predict,
    _select_student_schema,
    extract_with_ollama,
)


def make_image_bytes(width, height):
    output = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(output, format="PNG")
    return output.getvalue()


class OllamaExtractorTests(unittest.TestCase):
    def test_good_aadhaar_ocr_selects_relevant_student_fields(self):
        ocr_text = (
            "Government of India Aadhaar Card Unique Identification Authority of India "
            "Name Ravi Kumar Date of Birth 1990 01 02 Gender Male Address Pune Maharashtra "
            "Aadhaar Number 1234 5678 9012"
        )

        schema = _select_student_schema(ocr_text, MASTER_SCHEMA, "subject_wise_marks")

        self.assertIn("aadhaar_number", schema)
        self.assertIn("candidate_name", schema)
        self.assertNotIn("roll_number", schema)
        self.assertNotIn("percentage", schema)

    def test_good_marathi_aadhaar_ocr_selects_relevant_student_fields(self):
        ocr_text = (
            "भारत सरकार आधार कार्ड भारतीय विशिष्ट ओळख प्राधिकरण नाव रवी कुमार "
            "जन्म तारीख लिंग पुरुष पत्ता पुणे महाराष्ट्र आधार क्रमांक १२३४५६७८९०१२"
        )

        schema = _select_student_schema(ocr_text, MASTER_SCHEMA, "subject_wise_marks")

        self.assertIn("aadhaar_number", schema)
        self.assertNotIn("percentage", schema)

    def test_api_document_type_selects_fields_when_ocr_cannot_classify(self):
        schema = _select_student_schema(
            "x",
            MASTER_SCHEMA,
            "subject_wise_marks",
            document_type=" Aadhaar Card ",
        )

        self.assertIn("aadhaar_number", schema)
        self.assertIn("candidate_name", schema)
        self.assertNotIn("roll_number", schema)
        self.assertNotIn("percentage", schema)

    def test_weak_or_unrecognized_ocr_keeps_full_student_schema(self):
        weak_text = "Aadhaar card 12 34"
        unknown_text = (
            "A government document with readable text, but no recognized student "
            "document category, number, or title."
        )

        self.assertIs(
            _select_student_schema(weak_text, MASTER_SCHEMA, "subject_wise_marks"),
            MASTER_SCHEMA,
        )
        self.assertIs(
            _select_student_schema(unknown_text, MASTER_SCHEMA, "subject_wise_marks"),
            MASTER_SCHEMA,
        )
        self.assertIs(
            _select_student_schema(
                unknown_text, MASTER_SCHEMA, "subject_wise_marks", document_type="  "
            ),
            MASTER_SCHEMA,
        )

    def test_num_predict_scales_with_document_output_size(self):
        aadhaar_text = "Aadhaar"
        marksheet_text = "marksheet"

        self.assertEqual(_get_num_predict(aadhaar_text, "subject_wise_marks", True), 768)
        self.assertEqual(_get_num_predict(marksheet_text, "subject_wise_marks", True), 3072)
        self.assertEqual(_get_num_predict("", "subject_wise_marks", False), 2048)
        self.assertEqual(_get_num_predict("", "land_owners", False), 3072)

    def test_extraction_prompt_uses_filtered_student_fields(self):
        ocr_text = (
            "Government of India Aadhaar Card Unique Identification Authority of India "
            "Name Ravi Kumar Date of Birth 1990 01 02 Gender Male Address Pune Maharashtra "
            "Aadhaar Number 1234 5678 9012"
        )
        response = {
            "message": {
                "content": json.dumps(
                    {
                        "candidate_name": "Ravi Kumar",
                        "percentage": "90",
                        "date_of_birth": "",
                        "confidence": {"candidate_name": 0.99},
                    }
                )
            }
        }

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            result = asyncio.run(
                extract_with_ollama(
                    ocr_text,
                    None,
                    None,
                    MASTER_SCHEMA,
                    "subject_wise_marks",
                )
            )

        prompt = chat.call_args.kwargs["messages"][0]["content"]
        response_schema = chat.call_args.kwargs["format"]
        self.assertIn("- aadhaar_number:", prompt)
        self.assertNotIn("- percentage:", prompt)
        self.assertIn("flat JSON object", prompt)
        self.assertIn("do not include confidence", prompt)
        self.assertNotIn("fields", response_schema["properties"])
        self.assertNotIn("confidence", response_schema["properties"])
        self.assertIn("candidate_name", response_schema["properties"])
        self.assertEqual(response_schema["required"], ["document_type"])
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 768)
        self.assertEqual(result["extracted_fields"], {"candidate_name": "Ravi Kumar"})
        self.assertEqual(result["confidence"], {"candidate_name": 0.7})

    def test_reliable_ocr_sends_text_without_image(self):
        ocr_text = (
            "Government of India Aadhaar Card Unique Identification Authority of India "
            "Name Ravi Kumar Date of Birth 1990 01 02 Gender Male Address Pune Maharashtra "
            "Aadhaar Number 1234 5678 9012"
        )
        image_bytes = make_image_bytes(16, 16)
        response = {
            "message": {
                "content": json.dumps({"candidate_name": "Ravi Kumar"})
            }
        }

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    ocr_text,
                    image_bytes,
                    "image/png",
                    MASTER_SCHEMA,
                    "subject_wise_marks",
                )
            )

        message = chat.call_args.kwargs["messages"][0]
        self.assertIn(ocr_text, message["content"])
        self.assertNotIn("images", message)

    def test_explicit_document_type_filters_prompt_and_enables_type_rules(self):
        image_bytes = make_image_bytes(16, 16)
        response = {
            "message": {
                "content": json.dumps({"candidate_name": "Ravi Kumar"})
            }
        }

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            asyncio.run(
                extract_with_ollama(
                    "x",
                    image_bytes,
                    "image/png",
                    MASTER_SCHEMA,
                    "subject_wise_marks",
                    document_type="aadhaar_card",
                )
            )

        prompt = chat.call_args.kwargs["messages"][0]["content"]
        self.assertIn("- aadhaar_number:", prompt)
        self.assertNotIn("- percentage:", prompt)
        self.assertIn("Aadhaar-specific rules:", prompt)
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 768)

    def test_flat_output_omits_empty_arrays_and_empty_array_values(self):
        response = {
            "message": {
                "content": json.dumps(
                    {
                        "document_type": "marksheet",
                        "candidate_name": "Ravi Kumar",
                        "total_marks": "",
                        "subject_wise_marks": [
                            {"subject": "Mathematics", "marks_obtained": "91", "max_marks": None},
                            {"subject": "", "marks_obtained": "", "max_marks": ""},
                        ],
                    }
                )
            }
        }
        ocr_text = (
            "Statement of Marks marksheet candidate name Ravi Kumar total marks "
            "subject wise marks mathematics 91 marks obtained"
        )

        with patch("app.ollama_extractor.client.chat", return_value=response) as chat:
            result = asyncio.run(
                extract_with_ollama(
                    ocr_text,
                    None,
                    None,
                    MASTER_SCHEMA,
                    "subject_wise_marks",
                )
            )

        self.assertEqual(
            result["extracted_fields"],
            {
                "document_type": "marksheet",
                "candidate_name": "Ravi Kumar",
                "subjects_marks": [
                    {"subject": "Mathematics", "marks_obtained": "91"}
                ],
            },
        )
        self.assertEqual(
            result["confidence"],
            {
                "document_type": 0.7,
                "candidate_name": 0.7,
                "subjects_marks": 0.7,
            },
        )
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 3072)

    def test_flat_land_owner_array_omits_empty_optional_values(self):
        response = {
            "message": {
                "content": json.dumps(
                    {
                        "document_type": "land_record",
                        "district": "",
                        "land_owners": [
                            {
                                "khata_number": "17",
                                "owner_name": "Asha Patil",
                                "area": "",
                                "assessment": "",
                            }
                        ],
                    }
                )
            }
        }

        with patch("app.ollama_extractor.client.chat", return_value=response):
            result = asyncio.run(
                extract_with_ollama(
                    "Land record content",
                    None,
                    None,
                    COLLEGE_ESTABLISHMENT_SCHEMA,
                    "land_owners",
                )
            )

        self.assertEqual(
            result["extracted_fields"],
            {
                "document_type": "land_record",
                "land_owners": [{"khata_number": "17", "owner_name": "Asha Patil"}],
            },
        )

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

        self.assertIn("Only include keys for values you can actually find explicit evidence", prompt)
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

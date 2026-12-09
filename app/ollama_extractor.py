import json
import re
import ast
import logging
import io
import unicodedata
from ollama import Client
from pydantic import BaseModel
from PIL import Image
from app.config import settings
from app.extraction_utils import (
    QUALITY_THRESHOLD,
    assess_text_quality,
    filter_placeholders,
)
from app.schemas.student_documents import DOCUMENT_FIELD_GROUPS

logger = logging.getLogger(__name__)

OLLAMA_IMAGE_MAX_SIDE = 1280
GOOD_OCR_MIN_CHARS = 80
GOOD_OCR_MIN_WORDS = 8

client = Client(host=settings.ollama_host)

SYSTEM_PROMPT = """You are a document data extraction assistant. You extract structured
data from student/academic/government-issued documents (ID cards, marksheets, certificates,
caste/domicile certificates, forms, land records, society registration documents). Documents
may be in English, Marathi, or a mix of both — read and extract regardless of language.

Rules:
- ALWAYS include a 'document_type' entry in 'fields' as your very first entry, classifying
  the document using the categories given in the field list below. This is required even if
  you're unsure — pick the closest match.
- Only include fields you can actually find explicit evidence for in the document.
- Never guess or hallucinate — if a field isn't visibly present, DO NOT add it to the output
  at all, in ANY language. Do not write "not mentioned" or any equivalent phrase in English,
  Hindi, Marathi, or any other language — simply omit that field_name entirely from the
  'fields' array.
- Leave top-level arrays empty when the corresponding data is not visible in the document.
- confidence is a 0.0-1.0 score for how certain you are about that field's value.
- Normalize dates to YYYY-MM-DD.
{marksheet_rules}
- Reference/document numbers are ALWAYS a single field, even when part of the number is
  handwritten and part is printed. Never split one reference number across two separate
  field entries. EXAMPLE: if a document shows a printed line reading "No. MSC/SR/OBC/" then
  a handwritten insertion "R-4921" then printed "/200", the correct output is ONE field
  entry with value "MSC/SR/OBC/R-4921/200" — not two entries, one for the prefix and one
  for the handwritten part.
{geographic_rules}
{date_conflict_rules}
{aadhaar_rules}
{pan_rules}
"""

MARKSHEET_RULES = """Marksheet-specific rules:
- When a marks table is present, extract each subject mark only into the subject_wise_marks
  array, copying each value exactly; composite subjects may have marks above 100.
- Distinguish marks obtained from maximum marks on the Total Marks row; cross-check any
  spelled-out total.
"""

GEOGRAPHIC_RULES = """Geographic rules:
- Extract village, district, and state directly when explicitly stated. In "Place, Tal. Taluka
  (District)", Tal. introduces the taluka and the bracketed name is the district. Extract state
  only when explicitly stated; do not infer it.
"""

DATE_CONFLICT_RULES = """Date-reading rule:
- When a date appears in words and numeric form, cross-check every numeric digit against the
  words. If they conflict, lower confidence rather than guessing.
"""

AADHAAR_RULES = """Aadhaar-specific rules:
- The front-card Aadhaar number may be unlabeled and printed as three groups of four digits.
  Route it to aadhaar_number, not document_number, roll_number, or certificate_number.
- Standard Aadhaar cards normally show name, date of birth, gender, address, and Aadhaar
  number, plus the Unique Identification Authority of India when visible. Do not infer a
  parent's name unless a Father's Name or S/O field is explicitly shown.
"""

PAN_RULES = """PAN-specific rules:
- A PAN may be printed on its own line without a nearby label. Extract a standalone code in
  the exact format five uppercase letters, four digits, one uppercase letter as pan_number.
"""


def _detect_student_document_type(text: str | None) -> str | None:
    lowered_text = (text or "").lower()
    document_clues = {
        "aadhaar_card": ("aadhaar", "aadhar", "uidai", "आधार"),
        "pan_card": (
            "pan card", "pan_card", "permanent account number",
            "income tax department", "स्थायी लेखा संख्या",
        ),
        "marksheet": (
            "marksheet", "mark sheet", "statement of marks", "marks obtained", "total marks",
        ),
        "leaving_certificate": (
            "leaving certificate", "school leaving", "transfer certificate",
        ),
        "caste_certificate": ("caste certificate", "community certificate", "जात प्रमाणपत्र"),
        "domicile_certificate": (
            "domicile certificate", "residence certificate", "अधिवास प्रमाणपत्र",
        ),
        "income_certificate": ("income certificate", "उत्पन्न प्रमाणपत्र"),
        "id_card": ("identity card", "student id card", "school id card", "college id card"),
    }
    matches = [
        document_type
        for document_type, clues in document_clues.items()
        if any(clue in lowered_text for clue in clues)
    ]
    return matches[0] if len(matches) == 1 else None


def _select_student_schema(text: str | None, schema: dict, array_field: str) -> dict:
    cleaned_text = (text or "").strip()
    if (
        array_field != "subject_wise_marks"
        or len(cleaned_text) < GOOD_OCR_MIN_CHARS
        or len(cleaned_text.split()) < GOOD_OCR_MIN_WORDS
        or not _has_good_ocr_quality(cleaned_text)
    ):
        return schema

    document_type = _detect_student_document_type(cleaned_text)
    relevant_fields = DOCUMENT_FIELD_GROUPS.get(document_type)
    if not relevant_fields:
        return schema

    selected_schema = {
        field: description
        for field, description in schema.items()
        if field in relevant_fields
    }
    return selected_schema if "document_type" in selected_schema else schema


def _has_good_ocr_quality(text: str) -> bool:
    if assess_text_quality(text) >= QUALITY_THRESHOLD:
        return True

    if not any("\u0900" <= character <= "\u097f" for character in text):
        return False

    tokens = text.split()
    usable_tokens = sum(
        1
        for token in tokens
        if sum(
            unicodedata.category(character)[0] in {"L", "M", "N"}
            for character in token
        ) >= 2
    )
    return bool(tokens) and usable_tokens / len(tokens) >= QUALITY_THRESHOLD


def _is_marksheet_document(text: str | None) -> bool:
    lowered_text = (text or "").lower()
    has_identity_clue = any(
        clue in lowered_text
        for clue in (
            "aadhaar", "aadhar", "uidai", "आधार", "pan card", "pan_card",
            "permanent account number", "स्थायी लेखा संख्या",
        )
    )
    has_marksheet_clue = any(
        clue in lowered_text
        for clue in ("marksheet", "mark sheet", "marks obtained", "subject-wise marks", "total marks")
    )
    return has_marksheet_clue and not has_identity_clue


def _build_system_prompt(text: str | None, array_field: str) -> str:
    lowered_text = (text or "").lower()
    has_aadhaar_clue = any(
        clue in lowered_text for clue in ("aadhaar", "aadhar", "uidai", "आधार")
    )
    has_pan_clue = any(
        clue in lowered_text
        for clue in (
            "pan card", "pan_card", "permanent account number", "income tax department",
            "स्थायी लेखा संख्या",
        )
    )
    has_marksheet_clue = _is_marksheet_document(text)
    has_geographic_clue = any(
        clue in lowered_text
        for clue in ("taluka", "tal.", "village", "domicile", "khata", "survey number")
    ) or array_field == "land_owners"
    has_date_words_and_digits = bool(
        re.search(r"\b(?:nineteen|eighteen|twenty)\b.{0,50}\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", lowered_text)
    )

    return SYSTEM_PROMPT.format(
        marksheet_rules=MARKSHEET_RULES if has_marksheet_clue else "",
        geographic_rules=GEOGRAPHIC_RULES if has_geographic_clue else "",
        date_conflict_rules=DATE_CONFLICT_RULES if has_date_words_and_digits else "",
        aadhaar_rules=AADHAAR_RULES if has_aadhaar_clue else "",
        pan_rules=PAN_RULES if has_pan_clue else "",
    )


class ExtractionError(Exception):
    pass

class FieldEntry(BaseModel):
    field_name: str
    value: str
    confidence: float

class SubjectMark(BaseModel):
    subject: str
    marks_obtained: str
    max_marks: str = ""

class LandOwner(BaseModel):
    khata_number: str
    owner_name: str
    area: str = ""
    assessment: str = ""

class ExtractionSchema(BaseModel):
    fields: list[FieldEntry]
    subject_wise_marks: list[SubjectMark] = []
    land_owners: list[LandOwner] = []


def _parse_subjects_fallback(raw_value: str) -> list[dict] | None:
    """The model is inconsistent about how it formats subject data when it
    ignores the proper schema array — plain JSON, Python-dict-literal syntax
    (single-quoted), comma-separated 'SUBJECT: MARKS', or newline-separated
    'subject: X, marks_obtained: Y'. Try each in order, since we've now
    observed all four formats in practice."""
    raw_value = raw_value.strip()

    # Attempt 1: plain JSON (possibly prefixed with a label)
    try:
        cleaned = raw_value if raw_value.startswith("[") else (
            raw_value.split(":", 1)[-1].strip() if ":" in raw_value else raw_value
        )
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed
    except (json.JSONDecodeError, AttributeError):
        pass

    # Attempt 2: Python dict-literal syntax (single-quoted) — [{'subject': 'X', ...}, ...]
    try:
        cleaned = raw_value if raw_value.startswith("[") else (
            raw_value.split(":", 1)[-1].strip() if ":" in raw_value else raw_value
        )
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, list) and len(parsed) > 0 and all(isinstance(x, dict) for x in parsed):
            return parsed
    except (ValueError, SyntaxError):
        pass

    # Attempt 3: generic regex — finds "subject ... marks_obtained" key:value pairs
    pattern = re.compile(
        r'["\']?subject["\']?\s*:\s*["\']?([^,"\'\n]+?)["\']?\s*,?\s*'
        r'["\']?marks_obtained["\']?\s*:\s*["\']?([^,"\'\n]+?)["\']?\s*(?:,|\n|\}|$)',
        re.IGNORECASE,
    )
    matches = pattern.findall(raw_value)
    entries = []
    for subject, marks in matches:
        subject = re.sub(r"^[A-Z0-9]{1,3}\s+", "", subject.strip())
        marks = marks.strip()
        if subject and marks:
            entries.append({"subject": subject, "marks_obtained": marks, "max_marks": ""})
    if entries:
        return entries

    # Attempt 4: simple "SUBJECT: MARKS, SUBJECT: MARKS" comma list, no explicit keys
    entries = []
    for chunk in raw_value.split(","):
        chunk = chunk.strip()
        if ":" not in chunk:
            continue
        subject_part, marks_part = chunk.rsplit(":", 1)
        subject = re.sub(r"^[A-Z0-9]{1,3}\s+", "", subject_part.strip())
        marks = marks_part.strip()
        if subject and marks and subject.lower() not in ("subject", "marks_obtained"):
            entries.append({"subject": subject, "marks_obtained": marks, "max_marks": ""})
    return entries if entries else None

def _parse_keyvalue_list_fallback(raw_value: str, keys: list[str]) -> list[dict] | None:
    """Generalized version of the subject-marks recovery parser — handles the
    same JSON / Python-literal / regex-pair / comma-list formats, for any
    ordered pair of keys (e.g. khata_number+owner_name instead of subject+marks_obtained)."""
    raw_value = raw_value.strip()
    key_a, key_b = keys[0], keys[1]

    try:
        cleaned = raw_value if raw_value.startswith("[") else (
            raw_value.split(":", 1)[-1].strip() if ":" in raw_value else raw_value
        )
        parsed = json.loads(cleaned)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed
    except (json.JSONDecodeError, AttributeError):
        pass

    try:
        cleaned = raw_value if raw_value.startswith("[") else (
            raw_value.split(":", 1)[-1].strip() if ":" in raw_value else raw_value
        )
        parsed = ast.literal_eval(cleaned)
        if isinstance(parsed, list) and len(parsed) > 0 and all(isinstance(x, dict) for x in parsed):
            return parsed
    except (ValueError, SyntaxError):
        pass

    pattern = re.compile(
        rf'["\']?{key_a}["\']?\s*:\s*["\']?([^,"\'\n]+?)["\']?\s*,?\s*'
        rf'["\']?{key_b}["\']?\s*:\s*["\']?([^,"\'\n]+?)["\']?\s*(?:,|\n|\}}|$)',
        re.IGNORECASE,
    )
    matches = pattern.findall(raw_value)
    entries = [{key_a: a.strip(), key_b: b.strip()} for a, b in matches if a.strip() and b.strip()]
    return entries if entries else None

class ExtractionSchemaBase(BaseModel):
    fields: list[FieldEntry]
    subject_wise_marks: list[SubjectMark] = []
    land_owners: list[LandOwner] = []
    # both remain valid pydantic fields on the class — but we only PROMPT for
    # and PARSE the one relevant to this module, so the other stays empty and
    # doesn't dilute the model's attention via the prompt text itself.


def _resize_image_for_ollama(image_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(image_bytes)) as image:
        if max(image.size) <= OLLAMA_IMAGE_MAX_SIDE:
            return image_bytes

        image_format = image.format or "PNG"
        image.thumbnail(
            (OLLAMA_IMAGE_MAX_SIDE, OLLAMA_IMAGE_MAX_SIDE),
            Image.Resampling.LANCZOS,
        )
        output = io.BytesIO()
        save_options = {"quality": 90} if image_format in {"JPEG", "WEBP"} else {}
        image.save(output, format=image_format, **save_options)
        return output.getvalue()


async def extract_with_ollama(
    text: str | None, image_bytes: bytes | None, media_type: str | None,
    schema: dict, array_field: str,
) -> dict:
    full_schema = schema
    schema = _select_student_schema(text, schema, array_field)
    schema_filtered = len(schema) < len(full_schema)
    field_list = "\n".join(f"- {k}: {v}" for k, v in schema.items())

    if array_field == "subject_wise_marks" and _is_marksheet_document(text):
        array_instruction = (
            f"IMPORTANT — subject-wise marks: do NOT create a field_name called 'subjects', "
            f"'subject_wise_marks', or 'subjects_marks' inside 'fields'. Instead, use the "
            f"separate top-level 'subject_wise_marks' array. Add one entry per subject there, "
            f"with 'subject', 'marks_obtained', and 'max_marks'. CRITICAL: marks_obtained must "
            f"be copied EXACTLY as the single number printed in that subject's marks column."
            f"CRITICAL: marks_obtained must be copied EXACTLY as the single number printed in that "
            f"subject's marks column — character by character, do not calculate, split, sum, round, or "
            f"infer it from max_marks or any other value. Composite/vocational subjects can have "
            f"max_marks greater than 100 (e.g. 200), and their marks_obtained can correctly be a "
            f"3-digit number greater than 100 (e.g. '186') — do NOT truncate or reduce a 3-digit mark "
            f"to 2 digits just because most other subjects cap at 100. Read every digit of the printed "
            f"number carefully, including the hundreds digit if present."
        )
    elif array_field == "land_owners":
        array_instruction = (
            f"IMPORTANT — for land records with multiple owners/khatedars, use the top-level "
            f"'land_owners' array, NOT a field_name inside 'fields'. One entry per owner, with "
            f"khata_number, owner_name, area, and assessment."
        )
    else:
        array_instruction = ""

    user_prompt = (
        f"{_build_system_prompt(text, array_field)}\n\n"
        f"Extract any of these fields present in the document. For each one found, "
        f"add an entry to 'fields' with field_name (must match exactly), value, and confidence.\n\n{field_list}\n\n"
        f"{array_instruction}"
    )
    if text:
        user_prompt += f"\n\nDocument text extracted from all pages:\n{text[:15000]}"

    if not text and not image_bytes:
        raise ExtractionError("No text or image available for extraction")

    keep_alive_value = settings.ollama_keep_alive
    if keep_alive_value.strip() == "-1":
        keep_alive_value = -1

    message = {"role": "user", "content": user_prompt}
    if image_bytes:
        message["images"] = [_resize_image_for_ollama(image_bytes)]

    logger.info(
        "Sending request to Ollama model %s with user prompt length %d, schema fields %d "
        "(filtered=%s), \nSchema:\n%s",
        settings.ollama_model,
        len(user_prompt),
        len(schema),
        schema_filtered,
        schema
    )

    response = client.chat(
        model=settings.ollama_model,
        messages=[message],
        format=ExtractionSchemaBase.model_json_schema(),
        options={
            "temperature": 0,
            "top_k": 1,
            "num_ctx": 12288,
            "num_predict": 2048,
            "num_thread": 16,
            "repeat_penalty": 1.05,
        },
        think=False,
        keep_alive=keep_alive_value,
    )

    if response is None:
        logger.error("Ollama client.chat() returned None")
        raise ExtractionError("Ollama returned no response object")

    if isinstance(response, dict):
        message = response.get("message")
        content = message.get("content") if message else None
        thinking = message.get("thinking") if message else None
        done_reason = response.get("done_reason")
        eval_count = response.get("eval_count")
        total_duration = response.get("total_duration")
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None) if message else None
        thinking = getattr(message, "thinking", None) if message else None
        done_reason = getattr(response, "done_reason", None)
        eval_count = getattr(response, "eval_count", None)
        total_duration = getattr(response, "total_duration", None)

    if content is None:
        logger.error(f"Ollama response had no message content. Full response: {response}")
        raise ExtractionError("Ollama response contained no content")

    if not isinstance(content, str) or not content.strip():
        thinking_chars = len(thinking) if isinstance(thinking, str) else 0
        logger.error(
            "Ollama returned empty content (model=%s, done_reason=%s, eval_count=%s, "
            "total_duration=%s, thinking_chars=%s)",
            settings.ollama_model,
            done_reason,
            eval_count,
            total_duration,
            thinking_chars,
        )
        if done_reason == "length" and thinking_chars:
            message = (
                "Ollama exhausted its generation limit while producing thinking tokens, "
                "without returning final content; think=False was requested. Verify the "
                "Ollama server supports the model's thinking controls."
            )
            if settings.ollama_model.lower().startswith("qwen3-vl"):
                message += " Qwen3-VL requires Ollama 0.12.7 or newer."
            raise ExtractionError(message)
        raise ExtractionError(
            f"Ollama returned empty content (done_reason={done_reason or 'unknown'})"
        )

    logger.info(f"Ollama raw content: {content!r}")

    try:
        parsed = ExtractionSchemaBase.model_validate_json(content)
    except Exception as e:
        logger.error(f"Failed to parse Ollama content: {e}. Raw content: {content!r}")
        raise ExtractionError(f"Ollama returned unparseable structured output: {e}")

    extracted = {}
    confidence = {}
    for entry in parsed.fields:
        if entry is not None and entry.field_name in schema:
            extracted[entry.field_name] = entry.value
            confidence[entry.field_name] = entry.confidence

    # only attempt recovery/parsing for the array relevant to THIS module
    if array_field == "subject_wise_marks":
        SUBJECT_FIELD_ALIASES = {"subjects", "subject_wise_marks", "subjects_marks"}
        recovered = None
        for alias in SUBJECT_FIELD_ALIASES:
            if alias in extracted:
                raw_value = extracted.pop(alias)
                confidence.pop(alias, None)
                recovered = _parse_subjects_fallback(raw_value)
                break

        if recovered:
            extracted["subjects_marks"] = recovered
            confidence["subjects_marks"] = 0.85
        elif parsed.subject_wise_marks:
            extracted["subjects_marks"] = [
                {"subject": s.subject, "marks_obtained": s.marks_obtained, "max_marks": s.max_marks}
                for s in parsed.subject_wise_marks
            ]
            confidence["subjects_marks"] = 1.0

    elif array_field == "land_owners":
        LAND_OWNER_ALIASES = {"land_owners", "landowners", "owners"}
        recovered = None
        for alias in LAND_OWNER_ALIASES:
            if alias in extracted:
                raw_value = extracted.pop(alias)
                confidence.pop(alias, None)
                recovered = _parse_keyvalue_list_fallback(raw_value, ["khata_number", "owner_name"])
                break

        if recovered:
            extracted["land_owners"] = recovered
            confidence["land_owners"] = 0.85
        elif parsed.land_owners:
            extracted["land_owners"] = [
                {"khata_number": o.khata_number, "owner_name": o.owner_name, "area": o.area, "assessment": o.assessment}
                for o in parsed.land_owners
            ]
            confidence["land_owners"] = 1.0

    extracted, confidence = filter_placeholders(extracted, confidence)
    return {"extracted_fields": extracted, "confidence": confidence}
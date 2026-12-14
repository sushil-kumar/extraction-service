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
    is_placeholder_value,
)
from app.schemas.student_documents import DOCUMENT_FIELD_GROUPS

logger = logging.getLogger(__name__)

OLLAMA_IMAGE_MAX_SIDE = 1280
GOOD_OCR_MIN_CHARS = 80
GOOD_OCR_MIN_WORDS = 8
DEFAULT_OLLAMA_CONFIDENCE = 0.7
DEFAULT_NUM_PREDICT = 2048
SMALL_DOCUMENT_NUM_PREDICT = 768
KNOWN_DOCUMENT_NUM_PREDICT = 1536
LARGE_ARRAY_NUM_PREDICT = 3072

client = Client(host=settings.ollama_host)

SYSTEM_PROMPT = """You are a document data extraction assistant. You extract structured
data from student/academic/government-issued documents (ID cards, marksheets, certificates,
caste/domicile certificates, forms, land records, society registration documents). Documents
may be in English, Marathi, or a mix of both — read and extract regardless of language.

Rules:
- ALWAYS include document_type as a top-level key, classifying the document using the
  categories given in its field description. This is required even if you're unsure — pick
  the closest match.
- Only include keys for values you can actually find explicit evidence for in the document.
- Never guess or hallucinate — if a field isn't visibly present, DO NOT add it to the output
  at all, in ANY language. Omit missing, blank, null, placeholder, and empty-array values.
- Return one flat JSON object with the exact field keys listed below. Do not wrap fields in
  a "fields" object or add confidence scores.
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
  words. If they conflict, omit the date rather than guessing.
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
        "aadhaar_card": (
            "aadhaar", "aadhar", "uidai", "आधार"
        ),
        "pan_card": (
            "pan", "pan card", "pan_card", "permanent account number",
            "income tax department", "स्थायी लेखा संख्या",
        ),
        "marksheet": (
            "marksheet", "mark sheet", "statement of marks", "marks obtained", "total marks",
        ),
        "leaving_certificate": (
            "leaving certificate", "school leaving", "transfer certificate", "leaving", "transfer",
        ),
        "caste_certificate": (
            "caste", "caste certificate", "community certificate", "जात प्रमाणपत्र"
        ),
        "domicile_certificate": (
            "domicile", "domicile certificate", "residence certificate", "अधिवास प्रमाणपत्र",
        ),
        "income_certificate": (
            "income", "income certificate", "उत्पन्न प्रमाणपत्र"
        ),
        "id_card": (
            "identity card", "student id card", "school id card", "college id card"
        ),
    }
    matches = [
        document_type
        for document_type, clues in document_clues.items()
        if any(clue in lowered_text for clue in clues)
    ]
    return matches[0] if len(matches) == 1 else None


def _normalize_document_type_hint(document_type: str | None) -> str | None:
    if not document_type or not document_type.strip():
        return None

    normalized = re.sub(r"[\s-]+", "_", document_type.strip().lower())
    return {
        "aadhar": "aadhaar_card",
        "aadhar_card": "aadhaar_card",
        "aadhaar": "aadhaar_card",
        "pan": "pan_card",
    }.get(normalized, normalized)


def _resolve_student_document_type(
    text: str | None, document_type: str | None = None
) -> str | None:
    hinted_type = _normalize_document_type_hint(document_type)
    if hinted_type is not None:
        return hinted_type
    return _detect_student_document_type(text)


def _select_student_schema(
    text: str | None,
    schema: dict,
    array_field: str,
    document_type: str | None = None,
) -> dict:
    if array_field != "subject_wise_marks":
        return schema

    cleaned_text = (text or "").strip()
    document_type_hint = _normalize_document_type_hint(document_type)
    if document_type_hint is None and not _has_reliable_ocr(cleaned_text):
        return schema

    resolved_document_type = _resolve_student_document_type(cleaned_text, document_type_hint)
    relevant_fields = DOCUMENT_FIELD_GROUPS.get(resolved_document_type)
    if not relevant_fields:
        return schema

    selected_schema = {
        field: description
        for field, description in schema.items()
        if field in relevant_fields
    }
    return selected_schema if "document_type" in selected_schema else schema


def _get_num_predict(
    text: str | None,
    array_field: str,
    schema_filtered: bool,
    document_type: str | None = None,
) -> int:
    if array_field == "land_owners":
        return LARGE_ARRAY_NUM_PREDICT
    if not schema_filtered:
        return DEFAULT_NUM_PREDICT

    document_type = _resolve_student_document_type(text, document_type)
    if document_type in {"aadhaar_card", "pan_card", "id_card"}:
        return SMALL_DOCUMENT_NUM_PREDICT
    if document_type == "marksheet":
        return LARGE_ARRAY_NUM_PREDICT
    return KNOWN_DOCUMENT_NUM_PREDICT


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


def _has_reliable_ocr(text: str | None) -> bool:
    cleaned_text = (text or "").strip()
    return (
        len(cleaned_text) >= GOOD_OCR_MIN_CHARS
        and len(cleaned_text.split()) >= GOOD_OCR_MIN_WORDS
        and _has_good_ocr_quality(cleaned_text)
    )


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


def _build_system_prompt(
    text: str | None, array_field: str, document_type: str | None = None
) -> str:
    lowered_text = (text or "").lower()
    document_type_hint = _normalize_document_type_hint(document_type)
    if document_type_hint is not None:
        has_aadhaar_clue = document_type_hint == "aadhaar_card"
        has_pan_clue = document_type_hint == "pan_card"
        has_marksheet_clue = document_type_hint == "marksheet"
    else:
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
    confidence: float = DEFAULT_OLLAMA_CONFIDENCE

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
    # Retained to parse the older wrapped response format.


def _build_flat_output_schema(schema: dict, array_field: str) -> dict:
    non_empty_string = {"type": "string", "minLength": 1}
    properties = {}

    for field in schema:
        if field in {"subject_wise_marks", "land_owners"}:
            if field != array_field:
                continue
            if field == "subject_wise_marks":
                item_properties = {
                    "subject": non_empty_string,
                    "marks_obtained": non_empty_string,
                    "max_marks": non_empty_string,
                }
                required = ["subject", "marks_obtained"]
            else:
                item_properties = {
                    "khata_number": non_empty_string,
                    "owner_name": non_empty_string,
                    "area": non_empty_string,
                    "assessment": non_empty_string,
                }
                required = ["khata_number", "owner_name"]
            properties[field] = {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": item_properties,
                    "required": required,
                    "additionalProperties": False,
                },
            }
        else:
            properties[field] = non_empty_string

    output_schema = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if "document_type" in properties:
        output_schema["required"] = ["document_type"]
    return output_schema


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


def _normalize_array_entries(
    entries: list[dict],
    entry_model: type[BaseModel],
    required_fields: tuple[str, ...],
    optional_fields: tuple[str, ...],
) -> list[dict]:
    normalized = []
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            raise ValueError("Array entries must be JSON objects")
        if any(is_placeholder_value(raw_entry.get(field)) for field in required_fields):
            continue

        cleaned_entry = {
            field: value
            for field, value in raw_entry.items()
            if not is_placeholder_value(value)
        }
        entry = entry_model.model_validate(cleaned_entry).model_dump()
        normalized_entry = {field: entry[field] for field in required_fields}
        normalized_entry.update({
            field: entry[field]
            for field in optional_fields
            if not is_placeholder_value(entry.get(field))
        })
        normalized.append(normalized_entry)
    return normalized


def _parse_ollama_content(
    content: str, schema: dict, array_field: str
) -> tuple[dict, dict]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise ExtractionError(f"Ollama returned invalid JSON: {error}") from error

    if not isinstance(data, dict):
        raise ExtractionError("Ollama output must be a JSON object")

    extracted = {}
    confidence = {}
    raw_subject_marks = data.get("subject_wise_marks")
    raw_land_owners = data.get("land_owners")

    if "fields" in data:
        try:
            parsed = ExtractionSchemaBase.model_validate(data)
        except Exception as error:
            raise ExtractionError(f"Ollama returned invalid legacy output: {error}") from error

        raw_subject_marks = [
            entry.model_dump() for entry in parsed.subject_wise_marks
        ] or raw_subject_marks
        raw_land_owners = [
            entry.model_dump() for entry in parsed.land_owners
        ] or raw_land_owners

        for entry in parsed.fields:
            if entry.field_name in schema and not is_placeholder_value(entry.value):
                extracted[entry.field_name] = entry.value.strip()
                confidence[entry.field_name] = DEFAULT_OLLAMA_CONFIDENCE
            elif array_field == "subject_wise_marks" and entry.field_name in {
                "subjects", "subject_wise_marks", "subjects_marks",
            }:
                raw_subject_marks = _parse_subjects_fallback(entry.value) or raw_subject_marks
            elif array_field == "land_owners" and entry.field_name in {
                "land_owners", "landowners", "owners",
            }:
                raw_land_owners = _parse_keyvalue_list_fallback(
                    entry.value, ["khata_number", "owner_name"]
                ) or raw_land_owners
    else:
        for field, value in data.items():
            if field not in schema or field in {"subject_wise_marks", "land_owners"}:
                continue
            if is_placeholder_value(value) or isinstance(value, (dict, list, bool)):
                continue

            normalized_value = str(value).strip()
            if not is_placeholder_value(normalized_value):
                extracted[field] = normalized_value
                confidence[field] = DEFAULT_OLLAMA_CONFIDENCE

    try:
        if array_field == "subject_wise_marks" and isinstance(raw_subject_marks, list):
            marks = _normalize_array_entries(
                raw_subject_marks,
                SubjectMark,
                ("subject", "marks_obtained"),
                ("max_marks",),
            )
            if marks:
                extracted["subjects_marks"] = marks
                confidence["subjects_marks"] = DEFAULT_OLLAMA_CONFIDENCE
        elif array_field == "land_owners" and isinstance(raw_land_owners, list):
            owners = _normalize_array_entries(
                raw_land_owners,
                LandOwner,
                ("khata_number", "owner_name"),
                ("area", "assessment"),
            )
            if owners:
                extracted["land_owners"] = owners
                confidence["land_owners"] = DEFAULT_OLLAMA_CONFIDENCE
    except Exception as error:
        raise ExtractionError(f"Ollama returned an invalid structured array: {error}") from error

    extracted, confidence = filter_placeholders(extracted, confidence)
    return extracted, confidence


async def extract_with_ollama(
    text: str | None, image_bytes: bytes | None, media_type: str | None,
    schema: dict, array_field: str, document_type: str | None = None,
) -> dict:
    document_type_hint = document_type if array_field == "subject_wise_marks" else None
    full_schema = schema
    schema = _select_student_schema(text, schema, array_field, document_type_hint)
    schema_filtered = len(schema) < len(full_schema)
    num_predict = _get_num_predict(text, array_field, schema_filtered, document_type_hint)
    field_list = "\n".join(f"- {k}: {v}" for k, v in schema.items())

    resolved_document_type = _resolve_student_document_type(text, document_type_hint)
    if array_field == "subject_wise_marks" and (
        resolved_document_type == "marksheet"
        or (document_type_hint is None and _is_marksheet_document(text))
    ):
        array_instruction = (
            f"IMPORTANT — put subject-wise marks in the top-level 'subject_wise_marks' array, "
            f"with one entry per subject and keys 'subject', 'marks_obtained', and 'max_marks'. "
            f"Copy marks_obtained EXACTLY as the single number printed in that subject's marks "
            f"column — character by character; do not calculate, split, sum, round, or "
            f"infer it from max_marks or any other value. Composite/vocational subjects can have "
            f"max_marks greater than 100 (e.g. 200), and their marks_obtained can correctly be a "
            f"3-digit number greater than 100 (e.g. '186') — do NOT truncate or reduce a 3-digit mark "
            f"to 2 digits just because most other subjects cap at 100. Read every digit of the printed "
            f"number carefully, including the hundreds digit if present."
        )
    elif array_field == "land_owners":
        array_instruction = (
            f"IMPORTANT — for land records with multiple owners/khatedars, use the top-level "
            f"'land_owners' array. One entry per owner, with "
            f"khata_number, owner_name, area, and assessment."
        )
    else:
        array_instruction = ""

    user_prompt = (
        f"{_build_system_prompt(text, array_field, document_type_hint)}\n\n"
        f"Extract only values supported by the document. Return one flat JSON object using "
        f"the exact keys below. Omit missing or empty values; do not include confidence.\n\n"
        f"{field_list}\n\n"
        f"{array_instruction}"
    )
    # if text and _has_reliable_ocr(text):
    #     logger.info("Sending OCR text to Ollama model")
    #     user_prompt += f"\n\nDocument text extracted from all pages:\n{text[:15000]}"

    if not text and not image_bytes:
        raise ExtractionError("No text or image available for extraction")

    keep_alive_value = settings.ollama_keep_alive
    if keep_alive_value.strip() == "-1":
        keep_alive_value = -1

    message = {"role": "user", "content": user_prompt}
    if image_bytes : #and not _has_reliable_ocr(text):
        logger.info("Sending image to Ollama model")
        message["images"] = [_resize_image_for_ollama(image_bytes)]

    logger.info(
        "Sending request to Ollama model %s with user prompt length %d, schema fields %d "
        "(filtered=%s, num_predict=%d), \nSchema:\n%s",
        settings.ollama_model,
        len(user_prompt),
        len(schema),
        schema_filtered,
        num_predict,
        schema
    )

    response = client.chat(
        model=settings.ollama_model,
        messages=[message],
        format=_build_flat_output_schema(schema, array_field),
        options={
            "temperature": 0,
            "top_k": 1,
            "num_ctx": 12288,
            "num_predict": num_predict,
            "num_thread": 6,
            "repeat_penalty": 1.0,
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
        logger.error("Ollama response had no message content")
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

    logger.info("Ollama returned response content length %d", len(content))
    try:
        extracted, confidence = _parse_ollama_content(content, schema, array_field)
    except ExtractionError as error:
        logger.error("Failed to parse Ollama structured output: %s", error)
        raise

    return {"extracted_fields": extracted, "confidence": confidence}
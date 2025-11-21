import json
from app.schemas import ClinicalExtraction, DoctorReport, PatientExplanation
from app.llm import call_gemini, transcribe_audio_with_elevenlabs, transcribe_image_with_gemini
import io
import os
from PIL import Image
import pytesseract


# Optional: allow setting Tesseract path via env (useful on Windows)
if os.getenv("TESSERACT_PATH"):
    pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_PATH")


EXTRACTION_SYS = """You are a medical scribe assistant.
Extract clinically relevant fields from the input text.
Return STRICT JSON only in this schema:
{
  "patient": {"name": string|null, "age": string|null, "gender": string|null, "id": string|null},
  "symptoms": [string],
  "diagnosis": [string],
  "vitals": { "bp": string|null, "hr": string|null, "temp": string|null, "spo2": string|null, "rr": string|null },
  "medications": [ { "name": string, "dose": string|null, "frequency": string|null, "route": string|null, "duration": string|null } ],
  "advice": [string]
}
No extra commentary. If unknown, use null or empty list. Keep it concise.
"""
DOCTOR_REPORT_SYS = """You are generating a concise doctor-facing report based on a structured extraction.
Focus on signal over noise and keep it professional, with bullet points where useful."""
PATIENT_EXPLAIN_SYS = """You are explaining this prescription to a patient in plain language.
Be friendly, non-alarming, and actionable. Use short sentences. Avoid medical jargon."""



def audio_to_text_node(state: dict) -> dict:
    """
    Reads `audio_bytes` and optional `audio_mime` from state,
    uses Gemini to transcribe, writes `input_text`.
    """
    audio_bytes: bytes = state.get("audio_bytes")
    #mime: str = state.get("audio_mime", "audio/wav")
    if not audio_bytes:
        raise ValueError("audio_to_text_node: `audio_bytes` missing in state")

    #transcript = transcribe_audio_with_gemini(audio_bytes, mime)
    transcript = transcribe_audio_with_elevenlabs(audio_bytes)

    # Debug print so you can see transcript in console
    print("\n===== Audio Transcript =====")
    print(transcript)
    print("===== End Audio Transcript =====\n")

    return {"input_text": transcript}



def image_to_text_node(state: dict) -> dict:
    """
    Reads `image_bytes` from state, performs OCR, and writes `input_text`.
    This lets the rest of the graph (extract_clinical → …) stay unchanged.
    """
    image_bytes: bytes = state.get("image_bytes", b"")
    if not image_bytes:
        raise ValueError("image_to_text_node: `image_bytes` missing in state")

    # image = Image.open(io.BytesIO(image_bytes))
    # transcript = pytesseract.image_to_string(image) or ""

    transcript = transcribe_image_with_gemini(image_bytes)

    # Debug print so you can see OCR output in console
    print("\n===== OCR Extracted Text =====")
    print(transcript)
    print("===== End OCR Extracted Text =====\n")

    # IMPORTANT: return only the updated key(s) for LangGraph
    return {"input_text": transcript}



def extract_clinical_node(state: dict) -> dict:
    text = state["input_text"]
    prompt = f"{EXTRACTION_SYS}\n\nINPUT:\n{text}\n\nJSON:"
    raw = call_gemini(prompt, json_mode=True)

    # Try to parse JSON; if it fails, do a quick repair attempt
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Soft repair: find first/last brace block
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            data = json.loads(raw[start:end+1])
        else:
            raise

    extraction = ClinicalExtraction.model_validate(data)
    return {"extraction": extraction}



def doctor_report_node(state: dict) -> dict:
    extraction = state["extraction"]
    prompt = f"""{DOCTOR_REPORT_SYS}
STRUCTURED DATA (JSON):
{extraction.model_dump_json(indent=2)}

Write:
- A 3–6 line clinical summary.
- Keep headings: "Summary", "Key Items".
- Under "Key Items", bullet important symptoms, diagnosis, vitals abnormalities, and current meds."""
    text = call_gemini(prompt, json_mode=False)
    report = DoctorReport(summary=text, structured=extraction)
    return {"doctor_report": report}



def patient_explanation_node(state: dict) -> dict:
    extraction = state["extraction"]
    prompt = f"""{PATIENT_EXPLAIN_SYS}
STRUCTURED DATA (JSON):
{extraction.model_dump_json(indent=2)}

Write:
- Headline (1 line).
- Short explanation (6–10 short sentences).
- Medication table as JSON list with fields: name, why, how_to_take, side_effects (optional).
- Do list (3–6 items) and Don't list (2–5 items).
Return JSON strictly:
{{
  "headline": string,
  "explanation": string,
  "medication_table": [{{"name": string, "why": string, "how_to_take": string, "side_effects": string|null}}],
  "do_list": [string],
  "dont_list": [string]
}}"""
    raw = call_gemini(prompt, json_mode=True)

    # Try to parse JSON; if it fails, do a quick repair attempt
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Soft repair: find first/last brace block
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            data = json.loads(raw[start:end+1])
        else:
            raise

    # Parse patient JSON
    explanation = PatientExplanation.model_validate({
        "headline": data.get("headline", ""),
        "explanation": data.get("explanation", ""),
        "medication_table": data.get("medication_table", []),
        "do_list": data.get("do_list", []),
        "dont_list": data.get("dont_list", []),
    })
    return {"patient_explanation": explanation}

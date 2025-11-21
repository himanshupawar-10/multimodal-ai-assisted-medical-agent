import google.generativeai as genai
from app.config import get_settings
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs
import os

load_dotenv()

eleven = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

settings = get_settings()
genai.configure(api_key=settings.gemini_api_key)

def get_model():
    # You can attach system-instructions if desired via safety settings or content prompt
    return genai.GenerativeModel(settings.gemini_model_name)

def call_gemini(prompt: str, json_mode: bool = False) -> str:
    """
    Calls Gemini. If json_mode=True, we nudge it to produce JSON only.
    """
    model = get_model()
    # For stable JSON, we can use response_mime_type when available
    generation_config = {"temperature": 0.2}
    if json_mode:
        generation_config["response_mime_type"] = "application/json"

    resp = model.generate_content(
        prompt,
        generation_config=generation_config
    )
    return resp.text or ""


# --- AUDIO TRANSCRIPTION (ElevenLabs) ---
def transcribe_audio_with_elevenlabs(audio_bytes, model_id="scribe_v1", language_code="eng", diarize=False):
    """
    Convert audio bytes to text using ElevenLabs Scribe model.

    Returns the 'text' field from the response (plain transcript).
    """
    response = eleven.speech_to_text.convert(
        file=audio_bytes,
        model_id=model_id,
        language_code=language_code,
        diarize=diarize,
        tag_audio_events=False
    )
    #return response.get("text", "")
    return response.text



# --- IMAGE TRANSCRIPTION (Gemini) ---
def transcribe_image_with_gemini(image_bytes: bytes) -> str:
    """
    Use Gemini Vision model to transcribe handwritten or printed medical text from an image.
    """
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")

        prompt = (
            "You are a medical assistant. "
            "The user is uploading a doctor's handwritten prescription, notes, or medical report. "
            "Your task: Extract all text carefully, even if handwriting is unclear. "
            "Correct minor spelling mistakes, expand abbreviations if possible, "
            "and return plain text only (no explanations, no extra formatting). "
        )

        resp = model.generate_content(
            [
                {"mime_type": "image/png", "data": image_bytes},
                prompt,
            ]
        )

        return resp.text.strip() if resp.text else ""
    except Exception as e:
        print(f"[ERROR] Gemini image transcription failed: {e}")
        return ""





# --- AUDIO TRANSCRIPTION (Gemini) ---
# def transcribe_audio_with_gemini(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
#     """
#     Use Gemini 1.5 Pro to transcribe audio.
#     Returns plain text transcript (no metadata).
#     """
#     import google.generativeai as genai
#     import os

#     api_key = os.getenv("GOOGLE_API_KEY")
#     if not api_key:
#         raise RuntimeError("GOOGLE_API_KEY is not set")

#     genai.configure(api_key=api_key)
#     model = genai.GenerativeModel("gemini-1.5-flash")

#     system_prompt = (
#         "You are a medical transcription assistant. "
#         "Transcribe the provided audio. Return ONLY the verbatim transcript as plain text. "
#         "Do not add labels, timestamps, or extra commentary."
#     )

#     # Try the documented inline_data format first; fall back if SDK version differs.
#     try:
#         resp = model.generate_content(
#             [
#                 {"text": system_prompt},
#                 {"inline_data": {"mime_type": mime_type, "data": audio_bytes}},
#             ]
#         )
#     except Exception:
#         # Fallback older/newer SDK structure
#         resp = model.generate_content(
#             [
#                 system_prompt,
#                 {"mime_type": mime_type, "data": audio_bytes},
#             ]
#         )

#     text = getattr(resp, "text", "") or ""
#     return text.strip()

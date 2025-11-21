from app.graph import run_graph_text, run_graph_image, run_graph_audio
from app.schemas import ProcessResponse

def _response_from_state(state: dict) -> ProcessResponse:
    """
    Build the ProcessResponse from the streamed state structure:
      {
        'extract_clinical': {'extraction': ...},
        'doctor_report_node': {'doctor_report': ...},
        'patient_explanation_node': {'patient_explanation': ...}
      }
    """
    if "extract_clinical" not in state or "doctor_report_node" not in state or "patient_explanation_node" not in state:
        raise RuntimeError(f"Graph did not produce all outputs. Got keys: {state.keys()}")

    extraction = state["extract_clinical"]["extraction"]
    doctor_report = state["doctor_report_node"]["doctor_report"]
    patient_explanation = state["patient_explanation_node"]["patient_explanation"]

    return ProcessResponse(
        extraction=extraction,
        doctor_report=doctor_report,
        patient_explanation=patient_explanation,
    )

def process_text(text: str) -> ProcessResponse:
    state = run_graph_text(text)
    print("Graph state keys:", state.keys())  # DEBUG
    return _response_from_state(state)

def process_image_bytes(image_bytes: bytes) -> ProcessResponse:
    state = run_graph_image(image_bytes)
    print("Graph state keys:", state.keys())  # DEBUG
    return _response_from_state(state)

def process_audio_bytes(audio_bytes: bytes, mime_type: str) -> ProcessResponse:
    state = run_graph_audio(audio_bytes, mime_type)
    print("Graph state keys:", state.keys())
    return _response_from_state(state)

# Aliases so frontend can import clean names
process_image = process_image_bytes
process_audio = process_audio_bytes

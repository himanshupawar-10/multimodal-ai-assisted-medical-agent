from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from app.nodes import extract_clinical_node, doctor_report_node, patient_explanation_node, image_to_text_node, audio_to_text_node
from app.schemas import ClinicalExtraction, DoctorReport, PatientExplanation

class GraphState(TypedDict, total=False):
    # For text path
    input_text: str
    # For image path
    image_bytes: bytes
    # Audio path
    audio_bytes: bytes
    audio_mime: str
    # Outputs
    extraction: ClinicalExtraction
    doctor_report: DoctorReport
    patient_explanation: PatientExplanation
    error: Optional[str]

def build_graph(entry: str = "extract_clinical"):
    g = StateGraph(GraphState)

    # Core nodes
    g.add_node("extract_clinical", extract_clinical_node)
    g.add_node("doctor_report_node", doctor_report_node)
    g.add_node("patient_explanation_node", patient_explanation_node)
    
    # Entry → extract → (parallel) doctor & patient → END
    g.add_edge("extract_clinical", "doctor_report_node")
    g.add_edge("extract_clinical", "patient_explanation_node")
    # After both, stop. We’ll just let caller read state.
    g.add_edge("doctor_report_node", END)
    g.add_edge("patient_explanation_node", END)
    
    # Conditionally add the image node (only if entry is image mode)
    if entry == "image_to_text":
        g.add_node("image_to_text", image_to_text_node)
        g.add_edge("image_to_text", "extract_clinical")

    # Optionally add audio node (if entry is audio mode)
    if entry == "audio_to_text":
        g.add_node("audio_to_text", audio_to_text_node)
        g.add_edge("audio_to_text", "extract_clinical")
    
    # Entry point selectable
    g.set_entry_point(entry)

    return g.compile()

def _run_graph(initial_state: dict, entry: str) -> dict:
    app = build_graph(entry=entry)
    final_state = {}
    for s in app.stream(initial_state):
        print("STATE UPDATE:", s)  # DEBUG
        final_state.update(s)
    return final_state or {}


# Public helpers the service layer will call

def run_graph_text(text: str) -> dict:
    """Start at extract_clinical (text path)."""
    return _run_graph({"input_text": text}, entry="extract_clinical")

def run_graph_image(image_bytes: bytes) -> dict:
    """Start at image_to_text (image path)."""
    return _run_graph({"image_bytes": image_bytes}, entry="image_to_text")

def run_graph_audio(audio_bytes: bytes, mime_type: str) -> dict:
    return _run_graph({"audio_bytes": audio_bytes, "audio_mime": mime_type}, entry="audio_to_text")
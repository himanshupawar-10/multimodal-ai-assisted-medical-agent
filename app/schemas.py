from typing import List, Optional
from pydantic import BaseModel, Field

class ProcessRequest(BaseModel):
    text: str = Field(..., description="Raw clinical text input")

class PatientInfo(BaseModel):
    name: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    id: Optional[str] = None

class ClinicalExtraction(BaseModel):
    patient: PatientInfo = PatientInfo()
    symptoms: List[str] = []
    diagnosis: List[str] = []
    vitals: dict = {}
    medications: List[dict] = []  # [{name, dose, frequency, route, duration}]
    advice: List[str] = []

class DoctorReport(BaseModel):
    summary: str
    structured: ClinicalExtraction

class PatientExplanation(BaseModel):
    headline: str
    explanation: str
    medication_table: List[dict] = []  # [{name, why, how_to_take, side_effects?}]
    do_list: List[str] = []
    dont_list: List[str] = []

class ProcessResponse(BaseModel):
    extraction: ClinicalExtraction
    doctor_report: DoctorReport
    patient_explanation: PatientExplanation

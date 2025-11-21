from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import ProcessRequest, ProcessResponse
from app.service import process_text, process_image_bytes, process_audio_bytes
import mimetypes
from PIL import Image
import pytesseract
import io

app = FastAPI(title="Multimodal AI assisted Medical Agent", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

@app.get("/health")
def health():
    return {"status": "ok"}

# Text endpoint (unchanged)
@app.post("/process", response_model=ProcessResponse)
def process(req: ProcessRequest):
    return process_text(req.text)

# Image endpoint (NEW) → starts graph at image_to_text
@app.post("/process-image", response_model=ProcessResponse)
async def process_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    return process_image_bytes(image_bytes)

# Audio endpoint (NEW) → starts graph at audio_to_text
@app.post("/process-audio", response_model=ProcessResponse)
async def process_audio(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    mime = file.content_type or (mimetypes.guess_type(file.filename)[0] or "audio/wav")
    return process_audio_bytes(audio_bytes, mime)



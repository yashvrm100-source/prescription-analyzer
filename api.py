
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
from analyze_prescription import analyze_image
from pydantic import BaseModel
from pytesseract.pytesseract import TesseractNotFoundError
from fastapi.middleware.cors import CORSMiddleware
class AnalysisResponse(BaseModel):
    predicted_class: str
    confidence: float
    text_findings: list[str]
    status: str
    assessment: str
    recommendation: str | None
    review_required: bool
    extracted_text: str
    class_probabilities: dict[str, float]
    model_name: str
    model_version: str
    processing_time_ms: float

app = FastAPI(
    title="Prescription Analyzer API",
    description="AI-powered prescription alteration screening system",
    version="1.0.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

@app.get("/")
def home():
    return {
        "message": "Prescription Analyzer API is running",
        "version": "1.0.0"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
@app.post("/analyze", response_model=AnalysisResponse)
def analyze(file: UploadFile = File(...)):

    # Check file size (maximum 10 MB)
    if file.size is not None and file.size > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MB limit."
        )

    try:
        with Image.open(file.file) as image:

            # Check actual image format
            if image.format not in ("PNG", "JPEG"):
                raise HTTPException(
                    status_code=415,
                    detail="Only PNG and JPEG images are supported."
                )

            # Limit image dimensions
            if image.width * image.height > 20_000_000:
                raise HTTPException(
                    status_code=413,
                    detail="Image resolution is too large."
                )

            image.load()
            validated_image = image.copy()

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail="Image resolution is too large."
        )

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )
    try:
        report = analyze_image(validated_image)
        return report

    except TesseractNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="OCR service is unavailable. Tesseract is not installed or configured correctly."
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail="Analysis failed due to a processing error."
        ) from error

    finally:
        validated_image.close()
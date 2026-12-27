"""Local FastAPI endpoints for synthetic V3 pages. Run python v3_api.py.

Place beside patch_pilot.py, field_pilot.py, compare_reference.py and dataset_v3.
Use --with-api to serve the original API routes in the same process too.
The first startup fits the field model from train only. Nothing is saved.
"""
import argparse
import io
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel

import compare_reference
import field_pilot as field
import patch_pilot as patch

ROOT = Path(__file__).resolve().parent / "dataset_v3"
LIMIT = 10 * 1024 * 1024
SIZE = (640, 800)
_predict = None
_lock = threading.Lock()


class Result(BaseModel):
    mode: Literal["field_rgb", "reference"]
    status: Literal["review_required", "inconclusive", "no_indicators", "no_change_detected"]
    review_required: bool
    explanation: str
    field_score: float | None = None
    peak_changed_pixels: int | None = None
    strongest_region_xyxy: list[int] | None = None
    limitation: str = "Synthetic V3 only. This cannot establish authenticity."


def field_model():
    """Fit the original RGB field model once per process, including under concurrency."""
    global _predict
    with _lock:
        if _predict is None:
            patch.ROOT = ROOT
            names = patch.paired_names("train")
            if len(names) != 420:
                raise ValueError("Expected 420 pairs in dataset_v3/train.")
            data = field.extract("train", names)
            if data.shape != (420, 2, 70) or not np.isfinite(data).all():
                raise ValueError("Invalid field features. Check your V3 scripts.")
            _predict = patch.fit(data)
    return _predict


def decode(upload):
    if upload.size is not None and upload.size > LIMIT:
        raise HTTPException(413, "Each upload must be 10 MB or smaller.")
    raw = upload.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "Each upload must be 10 MB or smaller.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ("PNG", "JPEG") or getattr(im, "n_frames", 1) != 1:
                raise HTTPException(415, "Upload a single PNG or JPEG page.")
            if im.size not in (SIZE, SIZE[::-1]):
                raise HTTPException(422, "The model expects a 640 x 800 synthetic V3 page.")
            if "A" in im.getbands() or "transparency" in im.info:
                raise HTTPException(422, "Use a flattened RGB or grayscale image.")
            page = ImageOps.exif_transpose(im).convert("RGB")
            if page.size != SIZE:
                page.close()
                raise HTTPException(422, "Expected a portrait 640 x 800 V3 page.")
            return page
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image is too large.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(400, "Invalid or corrupted image.") from exc


def uncertain(mode, reason):
    return Result(mode=mode, status="inconclusive", review_required=True,
                  explanation=reason)


def screen(page):
    try:
        # Reuse the pilot's path/file-like interface without writing an upload.
        data = io.BytesIO()
        page.save(data, format="PNG")
        data.seek(0)
        local = patch.features(data)
        data.seek(0)
        fields = field.field_features(data)
    except ValueError:
        return uncertain("field_rgb", "Cannot locate the expected V3 page frame.")
    try:
        predict = field_model()
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        raise HTTPException(503, "Field model unavailable. Check dataset_v3/train.") from exc
    score = float(predict(np.r_[local, fields]))
    if not np.isfinite(score):
        return uncertain("field_rgb", "Model returned an invalid score.")
    flag = score > 0
    return Result(mode="field_rgb", status="review_required" if flag else "no_indicators",
                  review_required=flag, field_score=score,
                  explanation=("Visual differences warrant review." if flag else
                               "No model flag. Matched edits can be missed without an original."))


def compare_pages(original, page):
    for im in (original, page):
        try:
            field.locate_fields(im)
        except ValueError:
            return uncertain("reference", "Cannot locate both V3 frames. Check alignment.")
    result = compare_reference.compare(original, page)
    status = result["status"]
    if status == "inconclusive":
        return uncertain("reference", result["reason"])
    flag = status == "review_required"
    return Result(mode="reference", status=status, review_required=flag,
                  peak_changed_pixels=result.get("peak_changed_pixels"),
                  strongest_region_xyxy=result.get("strongest_region_xyxy"),
                  explanation=("Local differences from the supplied original warrant review."
                               if flag else "No difference exceeded the comparison cutoff."),
                  limitation="The caller must verify the original and page alignment. "
                             "A comparison cannot establish authenticity.")


router = APIRouter(prefix="/v3", tags=["Synthetic V3"])


@router.get("/health")
def health():
    return {"field_model_loaded": _predict is not None, "reference_comparison": True}


@router.post("/analyze", response_model=Result, response_model_exclude_none=True)
def analyze(file: UploadFile = File(..., description="Candidate V3 image"),
            reference: UploadFile | None = File(
                None, description="Optional trusted original for this exact page, aligned")):
    """Screen a 640 x 800 synthetic V3 page.

    One file uses the RGB field model. Its score is a decision value with a
    cutoff of zero, not a probability. A reference selects direct comparison
    only. The strongest 32 x 16 window uses [left, top, right, bottom] in
    pixels. A difference is a review cue. Inconclusive results need review.
    The server cannot verify that the supplied reference is trustworthy.
    """
    with ExitStack() as images:
        candidate = images.enter_context(decode(file))
        if reference is None:
            return screen(candidate)
        original = images.enter_context(decode(reference))
        return compare_pages(original, candidate)


app = FastAPI(title="Prescription Analyzer | Synthetic V3", version="0.1.0")
app.include_router(router)


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-api", action="store_true",
                        help="Also load api.py and its existing model/OCR dependencies.")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    target = app
    if args.with_api:
        from api import app as existing
        existing.include_router(router)
        target = existing
    print("Preparing RGB field model from 420 training pairs ...", flush=True)
    field_model()
    print(f"V3 ready. Open http://127.0.0.1:{args.port}/docs", flush=True)
    uvicorn.run(target, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()

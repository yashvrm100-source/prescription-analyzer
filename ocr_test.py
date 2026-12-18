
from pathlib import Path
import pytesseract
from PIL import Image

# Tesseract installation location
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Select a test prescription
IMAGE_PATH = (
    Path(__file__).resolve().parent
    / "dataset"
    / "test"
    / "synthetically_altered"
    / "0003.png"
)

# Load image
image = Image.open(IMAGE_PATH).convert("RGB")

# Extract text
extracted_text = pytesseract.image_to_string(image)

print("\n========== OCR RESULTS ==========")
print(extracted_text)
print("================================")

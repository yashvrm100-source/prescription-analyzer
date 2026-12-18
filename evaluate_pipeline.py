import io
from contextlib import redirect_stdout
from pathlib import Path

from analyze_prescription import analyze_prescription


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "dataset" / "test"

CLASSES = ["synthetically_altered", "unaltered"]

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}


# Store evaluation results
results = []
errors = []


# Run every test image through the complete pipeline
for actual_class in CLASSES:

    class_folder = TEST_DIR / actual_class

    if not class_folder.is_dir():
        raise FileNotFoundError(
            f"Test folder not found: {class_folder}"
        )

    image_paths = sorted(
        path for path in class_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for image_path in image_paths:

        try:
            # Hide individual reports during batch evaluation
            with redirect_stdout(io.StringIO()):
                report = analyze_prescription(image_path)

            if not isinstance(report, dict):
                raise TypeError("Decision Engine did not return a dictionary.")

            if "review_required" not in report:
                raise KeyError("Missing review_required in report.")

            results.append({
                "image": image_path.name,
                "actual": actual_class,
                "predicted": (
                    "synthetically_altered"
                    if report["review_required"]
                    else "unaltered"
                )
            })

        except Exception as error:
            errors.append((image_path.name, str(error)))


# Calculate final decision metrics
true_positive = sum(
    r["actual"] == "synthetically_altered"
    and r["predicted"] == "synthetically_altered"
    for r in results
)

false_negative = sum(
    r["actual"] == "synthetically_altered"
    and r["predicted"] == "unaltered"
    for r in results
)

false_positive = sum(
    r["actual"] == "unaltered"
    and r["predicted"] == "synthetically_altered"
    for r in results
)

true_negative = sum(
    r["actual"] == "unaltered"
    and r["predicted"] == "unaltered"
    for r in results
)

total = len(results)

accuracy = (
    (true_positive + true_negative) / total * 100
    if total else 0
)

precision = (
    true_positive / (true_positive + false_positive) * 100
    if true_positive + false_positive else 0
)

recall = (
    true_positive / (true_positive + false_negative) * 100
    if true_positive + false_negative else 0
)

f1_score = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)


# Display results
print("\n========== PIPELINE EVALUATION ==========")

print("Total images evaluated:", total)
print("Failed evaluations:", len(errors))

print("\nConfusion Matrix")
print("Rows = Actual | Columns = Predicted")
print("Columns: Altered, Unaltered")

print("Actual Altered:  ", true_positive, false_negative)
print("Actual Unaltered:", false_positive, true_negative)

print("\nFINAL DECISION METRICS")
print(f"Accuracy:  {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"Recall:    {recall:.2f}%")
print(f"F1-score:  {f1_score:.2f}%")

print("\nINCORRECT DECISIONS")

incorrect = [
    r for r in results
    if r["actual"] != r["predicted"]
]

if incorrect:
    for item in incorrect:
        print(
            f"{item['image']} | "
            f"Actual: {item['actual']} | "
            f"Predicted: {item['predicted']}"
        )
else:
    print("No incorrect decisions.")

if errors:
    print("\nEVALUATION ERRORS")

    for filename, error in errors:
        print(f"{filename}: {error}")

print("\nNote: Results apply only to this synthetic test dataset.")
print("========================================")
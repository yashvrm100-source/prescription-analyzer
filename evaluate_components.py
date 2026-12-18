import io
from contextlib import redirect_stdout
from pathlib import Path

from analyze_prescription import analyze_prescription


PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "dataset" / "test"

CLASSES = ["synthetically_altered", "unaltered"]

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".webp"
}

results = []
errors = []


# Run every image through the complete pipeline
for actual_class in CLASSES:

    class_folder = TEST_DIR / actual_class

    if not class_folder.is_dir():
        raise FileNotFoundError(class_folder)

    image_paths = sorted(
        path for path in class_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for image_path in image_paths:

        try:
            # Suppress individual image reports
            with redirect_stdout(io.StringIO()):
                report = analyze_prescription(image_path)

            if not isinstance(report, dict):
                raise TypeError("Invalid report returned.")

            required_keys = {
                "predicted_class",
                "text_findings",
                "review_required"
            }

            if not required_keys.issubset(report):
                raise KeyError("Decision Engine report is incomplete.")

            results.append({
                "actual": actual_class,

                "vision": report["predicted_class"],

                "text": (
                    "synthetically_altered"
                    if report["text_findings"]
                    else "unaltered"
                ),

                "combined": (
                    "synthetically_altered"
                    if report["review_required"]
                    else "unaltered"
                )
            })

        except Exception as error:
            errors.append((image_path.name, str(error)))


# Calculate performance metrics
def calculate_metrics(predictions):

    tp = sum(
        r["actual"] == "synthetically_altered"
        and r[predictions] == "synthetically_altered"
        for r in results
    )

    fn = sum(
        r["actual"] == "synthetically_altered"
        and r[predictions] == "unaltered"
        for r in results
    )

    fp = sum(
        r["actual"] == "unaltered"
        and r[predictions] == "synthetically_altered"
        for r in results
    )

    tn = sum(
        r["actual"] == "unaltered"
        and r[predictions] == "unaltered"
        for r in results
    )

    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total * 100 if total else 0
    precision = tp / (tp + fp) * 100 if tp + fp else 0
    recall = tp / (tp + fn) * 100 if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return tp, fn, fp, tn, accuracy, precision, recall, f1


# Display comparison
print("\n========== COMPONENT ABLATION STUDY ==========")
print("Successfully evaluated:", len(results))
print("Failed evaluations:", len(errors))

strategies = [
    ("VISION ONLY", "vision"),
    ("TEXT ONLY", "text"),
    ("COMBINED SYSTEM", "combined")
]

for title, key in strategies:

    metrics = calculate_metrics(key)

    tp, fn, fp, tn, accuracy, precision, recall, f1 = metrics

    print(f"\n========== {title} ==========")

    print("Confusion Matrix")
    print("Actual Altered:  ", tp, fn)
    print("Actual Unaltered:", fp, tn)

    print(f"Accuracy:  {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall:    {recall:.2f}%")
    print(f"F1-score:  {f1:.2f}%")


if errors:
    print("\nEVALUATION ERRORS")

    for filename, error in errors:
        print(filename, ":", error)


print("\nNote: Evaluation uses synthetic test data only.")
print("===============================================")
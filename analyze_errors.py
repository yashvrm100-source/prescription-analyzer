import pandas as pd

manifest = pd.read_csv("dataset_v3/manifest.csv")
predictions = pd.read_csv("prediction_inspection.csv")

altered = predictions[
    (predictions["dataset"] == "V3") &
    (predictions["actual"] == "synthetically_altered")
]

merged = altered.merge(
    manifest[manifest["label"] == "synthetically_altered"],
    left_on="image",
    right_on="filename",
)

print(merged.groupby("alteration_type")["correct"].agg(
    ["count", "sum", "mean"]
))

failed = merged[(merged["alteration_type"] == "cover_replace") & (~merged["correct"])]
print(failed["image"].head())
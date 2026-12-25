from PIL import Image, ImageChops

original = Image.open(
    "dataset_v3/test/unaltered/0082.png"
).convert("RGB")

altered = Image.open(
    "dataset_v3/test/synthetically_altered/0082.png"
).convert("RGB")

# Find the region where the two images differ.
difference = ImageChops.difference(original, altered)

mask = difference.convert("L").point(
    lambda value: 255 if value > 25 else 0
)

bbox = mask.getbbox()

if bbox is None:
    print("No differences detected.")
    raise SystemExit

# Add padding around the changed region.
padding = 50

left = max(0, bbox[0] - padding)
top = max(0, bbox[1] - padding)
right = min(original.width, bbox[2] + padding)
bottom = min(original.height, bbox[3] + padding)

crop_box = (left, top, right, bottom)

original_crop = original.crop(crop_box)
altered_crop = altered.crop(crop_box)

# Enlarge both crops for inspection.
scale = 1

original_crop = original_crop.resize(
    (original_crop.width * scale, original_crop.height * scale),
    Image.Resampling.NEAREST
)

altered_crop = altered_crop.resize(
    (altered_crop.width * scale, altered_crop.height * scale),
    Image.Resampling.NEAREST
)

# Place them side by side.
comparison = Image.new(
    "RGB",
    (
        original_crop.width,
        original_crop.height + altered_crop.height
    ),
    "white"
)

comparison.paste(original_crop, (0, 0))
comparison.paste(altered_crop, (0, original_crop.height))

comparison.save("crop_comparison_0082.png")

print("Crop comparison saved!")
print("Changed region:", bbox)
print("Crop dimensions:", original_crop.size)

# Simulate the model's 224x224 input.
original_small = original.resize((448, 448))
altered_small = altered.resize((448, 448))

comparison_small = Image.new("RGB", (896, 448), "white")

comparison_small.paste(original_small, (0, 0))
comparison_small.paste(altered_small, (448, 0))

comparison_small.save("model_input_comparison.png")

print("Model input comparison saved!")
from PIL import Image, ImageChops, ImageEnhance

altered = Image.open(
    "dataset_v3/test/synthetically_altered/0082.png"
).convert("RGB")

original = Image.open(
    "dataset_v3/test/unaltered/0082.png"
).convert("RGB")

difference = ImageChops.difference(original, altered)

difference = ImageEnhance.Contrast(difference).enhance(4)

difference.save("difference_0082.png")

print("Difference image saved!")

# Crop and enlarge the Sample ID area
box = (210, 220, 450, 300)

original_crop = original.crop(box).resize(
    (720, 240), Image.Resampling.NEAREST
)

altered_crop = altered.crop(box).resize(
    (720, 240), Image.Resampling.NEAREST
)

comparison = Image.new("RGB", (720, 480), "white")
comparison.paste(original_crop, (0, 0))
comparison.paste(altered_crop, (0, 240))

comparison.save("sample_id_zoom.png")

print("Zoomed comparison saved!")
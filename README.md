# Prescription Analyzer 📝

An AI/ML project I'm building to experiment with detecting suspicious modifications in prescription-style documents using computer vision and OCR.

## V3 backend beta

This beta screens fictional 640 × 800 pages in the six V3 layouts. The RGB field model correctly classified **174 of 180 synthetic test images (96.67%)**. It missed all 21 edits in a separate validation experiment where the replacement text matched both the original font size and ink. With a trusted, aligned original, direct comparison flagged all 21 of those edits.

The two modes answer different questions. Neither can establish prescription authenticity. See the [experiments and limitations](#v3-experiments-on-synthetic-documents).

### Run locally

Use Python 3.10 or newer in a virtual environment. Run the following commands from the project root.

```bash
python -m pip install -r requirements-v3.txt
```

If you do not already have `dataset_v3`, run `python make_dataset_v3.py` once. Keep the same generator, fonts and Pillow version when reproducing the validation controls. The API fits the field model in memory from 420 training pairs at startup. Datasets and trained weights stay local.

```bash
python v3_api.py
```

Open [the interactive API docs](http://127.0.0.1:8001/docs). Check `GET /v3/health` for `field_model_loaded` and `reference_comparison`. Send a PNG or JPEG to `POST /v3/analyze` using multipart form data. Each upload can be up to 10 MB.

| Uploads | Mode | What the response means |
|---|---|---|
| `file` alone | `field_rgb` | A positive `field_score` triggers review. This score is a decision value, not a probability. A result of `no_indicators` can miss visually consistent edits. |
| `file` and `reference` | `reference` | Compares the candidate to a trusted original of that same page. `strongest_region_xyxy` gives the left, top, right and bottom pixel coordinates of the 32 × 16 window with the most changed pixels when flagged. |

The caller must establish the original's provenance and alignment. `no_change_detected` means the comparison found no difference above its cutoff. Treat `inconclusive` as requiring review. The beta does not automatically realign shifted pages.

Run `python compare_reference.py --field-test` to reproduce both evaluations. The standalone V3 route does not run OCR. To also serve the separate legacy routes, use `python v3_api.py --with-api` with the original analyzer dependencies and V1 checkpoint available.

## Original MobileNet and OCR pipeline

The basic idea is to analyse a document image and look for signs that some of its information might have been modified.

For this, I'm combining two different approaches:

- **MobileNetV3 Small** – looks at the document visually and classifies it as altered or unaltered.
- **Tesseract OCR** – extracts the text from the document so we can examine its contents.

The extracted text goes through a small Text Analysis Engine, and both results are passed to a Decision Engine which generates a final report.

I wanted to experiment with combining visual information and textual information instead of depending on just one method.

### Original pipeline architecture

```text
             Document Image
                    |
          +---------+---------+
          |                   |
          v                   v
      MobileNetV3          Tesseract OCR
          |                   |
          v                   v
    Image Prediction      Extracted Text
                              |
                              v
                       Text Analysis
          |                   |
          +---------+---------+
                    |
                    v
              Decision Engine
                    |
                    v
              Final Report
```

Nothing too complicated architecturally at the moment. The idea is to keep the components separate so they can be improved individually.

## Tech I've been using

| Technology | What I'm using it for |
|---|---|
| Python | Main development |
| FastAPI and Uvicorn | Local API and interactive documentation |
| NumPy | Field features, kernel ridge regression and reference comparison |
| PyTorch | Deep learning |
| Torchvision | MobileNetV3 |
| Pillow | Generating synthetic documents |
| Tesseract OCR | Text extraction |
| Pytesseract | Connecting OCR with Python |
| Scikit-learn | Evaluation metrics |

I'm developing and testing it locally on an NVIDIA RTX 3050 Laptop GPU (4 GB VRAM).

## The dataset journey

One of the bigger parts of this project has been creating training data.

I started with a fairly simple dataset and gradually made things more challenging.

| Version | Images | What changed |
|---|---:|---|
| V1 | 240 | Basic document templates and alterations |
| V2 | 480 | More varied text modifications |
| V3 | 1,200 | Different layouts, fonts, alterations and image quality |

That's **1,920 synthetic images in total**.

### A little more about V3

V3 was a pretty important step because I didn't want the model to simply learn to recognise an obvious red mark or some fixed visual indicator.

It contains six different document layouts:

- Single column
- Two column
- Table
- Boxed cards
- Compact register
- Sectioned

And five alteration methods:

- Cover and replace
- Strike and rewrite
- Overprint
- Append correction
- Multi-field alteration

I also introduced harmless annotations, rotation, brightness and contrast changes, blur and JPEG compression.

The idea was to make the dataset less predictable.

V3 contains 600 original fictional documents, with an unaltered and synthetically altered version of each.

I wrote a separate validation script for it. The structural audit completed with zero errors and zero warnings.

I also started checking some images manually with Tesseract because a dataset passing structural validation doesn't necessarily mean the generated alterations are visually good.

## MobileNet baseline

I'm using MobileNetV3 Small for the image classification part.

Initially, I used pretrained ImageNet weights and transfer learning. The feature extraction layers were frozen while I trained the final classification layer.

Later, I started experimenting with fine-tuning some of the feature extraction layers.

The classification task currently has two classes:

```text
synthetically_altered
unaltered
```

### First results

The original V1 experiment achieved 100% accuracy on its small synthetic test set.

However, I wasn't satisfied with how simple V1 was, so I created V2 and V3 and tried training on both together.

The first combined experiment gave these results:

| Metric | V2 test | V3 test |
|---|---:|---:|
| Accuracy | 62.50% | 60.00% |
| Precision | 90.91% | 65.52% |
| Recall | 27.78% | 42.22% |
| F1-score | 42.55% | 51.35% |

Best validation accuracy was 60.71%.

Not exactly the results I was hoping for.

The recall is particularly concerning because the model is missing quite a few altered documents.

But that's also why I wanted to make the datasets more challenging. A model getting 100% on an easy dataset doesn't necessarily mean it's learning the right things.

I'm currently investigating what went wrong and how to improve it.

## Current project structure

A simplified look at the important files:

```text
prescription-analyzer/
│
├── dataset generators
├── train_model.py/
│   ├── training_script.py
│   └── models/
│
├── dataset_v2/
├── dataset_v3/
│
├── v3_api.py
├── compare_reference.py
├── field_pilot.py
├── patch_pilot.py
├── api.py
├── analyze_prescription.py
├── text_analyzer.py
├── decision_engine.py
│
├── train_model_v2v3.py
│
├── evaluate_model.py
├── evaluate_pipeline.py
├── evaluate_components.py
│
├── validate_dataset_v3.py
├── preview_dataset_v3.py
│
├── predict.py
├── ocr_test.py
├── check_gpu.py
│
└── README.md
```

The generated datasets, virtual environment and model checkpoints are currently kept locally rather than uploaded directly to GitHub.

## What's next?

The V3 backend and model are frozen for the synthetic beta. Future work includes a frontend, testing on unfamiliar layouts and handling page alignment.

## Things worth knowing

This project currently uses fictional, synthetically generated documents. It has not been validated on real prescriptions.

The classifier screens pages for visual inconsistencies.

OCR can also struggle with overlapping or poorly rendered text.

So this is an experimental document alteration analysis project, not a clinically validated prescription verification system.

Any suspicious result should be treated as something requiring further human review.

---

**Current status** — Synthetic V3 backend beta.

Built with Python, PyTorch and a lot of trial and error.

## V3 experiments on synthetic documents

The field model caught **87 of 90 edits** on standard V3 validation pages. When replacements matched the original font size and ink, the same model caught **0 of 21**. The V3 API offers reference comparison when a trusted original is available.

### Comparing the models

Each V3 split keeps both versions of a source together. The new models train on 420 pairs and score one page at a time. The validation and test splits each contain 90 edited pages and 90 originals.

| Model | Split | Accuracy | Edits caught | Misses | False alarms |
|---|---|---:|---:|---:|---:|
| V1 MobileNetV3 | Validation | 50.0% | 1/90 | 89 | 1/90 |
| Patches | Validation | 83.3% | 68/90 | 22 | 8/90 |
| Patches + field consistency | Validation | 97.2% | 85/90 | 5 | 0/90 |
| Patches + field consistency + ink color | Validation | 98.3% | 87/90 | 3 | 0/90 |
| Patches | Test | 81.67% | 61/90 | 29 | 4/90 |
| Patches + field consistency + ink color | Test | 96.67% | 85/90 | 5 | 1/90 |

V1 missed all 126 edits across the V2 and V3 test splits. Adding the red V1 training marker to clean V3 validation pages raised the number flagged from 1/90 to 90/90. A gray version triggered 12/90.

The patch model measures ink density and spacing in overlapping regions at the original resolution. The field model also compares six values on each page using the known geometry of six synthetic layouts. Both use quadratic kernel ridge regression. On the standard V3 test split, the RGB model had 94.44% recall and 98.84% precision.

### Does the model recognize an edit when the styling matches?

The replacement experiment reproduced all 21 original and 21 edited validation controls pixel for pixel. Each variant kept the replacement text fixed and changed its appearance.

| Replacement style | Field model without extra RGB features | Field model with RGB features |
|---|---:|---:|
| Standard V3 | 18/21 | 19/21 |
| Original font size | 1/21 | 7/21 |
| Original ink | 16/21 | 16/21 |
| Both matched | 0/21 | 0/21 |

The second check compared scores from each set of 21 edits against all 90 validation originals. The RGB model's ROC AUC fell from **1.000 to 0.633** when both properties matched. Only 12 of 21 matched edits scored higher than their own originals. Catching 19 matched edits by lowering the cutoff would flag at least **65 of 90 clean pages**. With at most four false alarms, the best cutoff could catch just one matched edit. No threshold was changed.

These measurements describe one local synthetic dataset. Font availability and rendering affect the results. The model can miss visually consistent edits and cannot establish document authenticity.

### Comparison with a trusted original

Each row uses the same 21 validation sources. The JPEG variants use quality 80. The shift control moves an unedited copy two pixels to the right.

| Candidate | Result with the aligned original supplied |
|---|---|
| Clean copy | 21/21 no change detected |
| Clean JPEG | 21/21 no change detected |
| Matched edit | 21/21 flagged for review |
| Matched edit JPEG | 21/21 flagged for review |
| Shifted clean copy | 21/21 inconclusive |

The comparison uses a second image. Its results are separate from the single-image test accuracy above.

### Running the experiments

Use NumPy and Pillow from the project root. If the V3 dataset is missing, generate it once with `python make_dataset_v3.py`. The replacement controls require the same generator, fonts and rendering environment used to create the dataset.

```bash
python patch_pilot.py
python field_pilot.py
python check_replacements.py
python check_scores.py
python evaluate_patch_test.py
```

With the local V1 checkpoint, class names and analyzer dependencies available, run `python patch_pilot.py --compare-v1` for the marker check. To evaluate the V1 classifier on both test splits, run `python evaluate_v1_on_v2v3.py` with V2 and V3 present.

## Earlier MobileNet experiments

### Image Classification Experiments

The original pipeline uses MobileNetV3 Small with ImageNet-pretrained weights to distinguish between synthetically altered and unaltered prescription images.

Two input resolutions have been investigated:

| Experiment | V2 Test Accuracy | V3 Test Accuracy |
|---|---:|---:|
| 224 × 224 | 62.50% | 59.44% |
| 448 × 448 | 51.39% | 50.56% |

*Note: These results correspond to the evaluated checkpoints from their respective experiments, not necessarily the same training run.*

### Training Diagnostics

Further experiments revealed that the 448 × 448 classifier struggled to learn meaningful distinctions, even on its training dataset.

The logged 448px checkpoint achieved:

- Training accuracy: 51.79%
- Training images: 840
- Altered images correctly classified: 68/420
- Unaltered images correctly classified: 367/420

Accuracy by alteration type on the altered training images:

| Alteration Type | Accuracy |
|---|---:|
| append_correction | 17.65% |
| cover_replace | 9.20% |
| multi_field | 19.05% |
| overprint | 22.62% |
| strike_rewrite | 12.50% |

These results indicate that the current visual classifier is not reliable.

### Ongoing Investigation

Experiments and diagnostics currently include:

- Image-pair pixel difference analysis.
- Training-set prediction inspection.
- Controlled overfitting experiments.
- Comparison of 224px and 448px input resolutions.
- Batch Normalization investigation.
- Image resizing and aspect-ratio preservation analysis.

The original prescription images have a 640 × 800 resolution. The current square resizing approach changes their aspect ratio, potentially affecting small text and numerical details. Aspect-preserving preprocessing is being investigated.

### MobileNet limitations

The MobileNet classifier has no validation for real-world prescription verification.

The dataset is synthetic, and the model has not demonstrated reliable detection even on its synthetic training data.

Further work is required on preprocessing, feature extraction, model evaluation and potentially alternative detection approaches.

All experimental results are diagnostic findings, not evidence of real-world detection performance.
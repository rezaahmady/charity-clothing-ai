# AI-Assisted Clothing Quality Assessment for Charity Donations

A Flask web app that checks donated clothing **before it is collected**. The user uploads a photo and the app classifies the item as **sellable**, **recyclable** or **unsuitable for reuse**. Each result comes with a confidence score, a defect analysis and a plain-English explanation.

Built as my BSc (Hons) Computer Science final-year project at the University of Roehampton (2026).

▶️ **[Watch the demo video](https://drive.google.com/file/d/1hSXIfiv6dnyLU8nj4GVUg03uYoUSRhQw/view?usp=sharing)**

![Homepage](screenshots/homepage.png)

---

## The problem

UK charity shops get large volumes of donated clothing, and staff or volunteers check every item by hand after it has been collected. Much of it turns out to be unsellable, which wastes transport, handling time and disposal costs. This project tests whether a simple image-based check *before* donation could cut that waste.

## How it works

The system is **hybrid**: a deep learning model does not decide on its own. Its prediction is checked by image-based defect detection and a set of rules.

```
Upload → Image quality check → MobileNetV2 classification → Defect detection → Rule-based refinement → Result
```

1. **Image quality check.** Images that are too dark or too blurry are rejected, and the user is shown how to take a better photo.
2. **Classification.** A MobileNetV2 model, fine-tuned with transfer learning in TensorFlow, predicts one of the three categories and gives a confidence score. Images are resized to 224×224 and normalised first.
3. **Defect detection.** Edge detection and colour analysis look for visible tears and stains and give each image a severity level: *none, minor, moderate* or *severe*.
4. **Decision refinement.** Rules combine the model's output with the defect severity. For example, items with severe defects are always marked unsuitable, and clean items with no detected defects can't be marked unsuitable.
5. **Result.** The results page shows the final category, the confidence score, the defect analysis, an estimated value range and an explanation of the decision. Low-confidence results are flagged for manual review.
6. **Logging.** Every result is written to a CSV file for later analysis.

![Example result](screenshots/result.png)

## Tech stack

- **Python**, **Flask**: web application and backend
- **TensorFlow / Keras**, **MobileNetV2**: transfer-learning image classifier
- **NumPy**, **Pillow**: image processing and data handling
- **HTML / CSS**: multi-step user interface
- **CSV**: result logging

## Running it locally

```bash
git clone https://github.com/rezaahmady/charity-clothing-ai.git
cd charity-clothing-ai
pip install -r requirements.txt

# Optional: retrain the model
python train_model.py

# Start the app
python app.py
```

Then open http://127.0.0.1:5000/ in your browser.

## Results

The full system was tested on a small set of unseen images across the three categories:

| Actual \ Predicted | Sellable | Recyclable | Unsuitable |
|---|---|---|---|
| **Sellable** | 6 | 1 | 1 |
| **Recyclable** | 1 | 5 | 1 |
| **Unsuitable** | 0 | 1 | 5 |

About **three-quarters** of the images were classified correctly. Most mistakes were between neighbouring categories, especially borderline sellable and recyclable items. The model on its own struggled with plain garments that have few visual features. The defect-detection and rule layer fixed several of these mistakes.

## Limitations and next steps

- **Small dataset.** The training set has roughly 30–50 self-collected images per class. A larger and more varied dataset is the biggest next improvement.
- **Sensitive to photo conditions.** Lighting, background and resolution affect accuracy, and the defect detector can mistake folds, shadows or patterns for damage.
- **Limited evaluation.** The next step is a larger held-out test set with per-class precision, recall and F1.
- **Simple price estimate.** The value estimate is rule-based rather than drawn from real resale data.
- **Possible extensions.** A mobile app, cloud deployment and integration with charity intake systems.

The system is designed as a **decision-support tool**. Its results are recommendations, and a person makes the final call.

## Author

**Mohammad Reza Ahmadi**: [GitHub](https://github.com/rezaahmady) · rezaahmady752@outlook.com

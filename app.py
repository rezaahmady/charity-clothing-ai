import os
import csv
import uuid
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, session
from PIL import Image
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "secret_key_for_sessions")

UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "model/clothing_model.keras"
DATA_FOLDER = "data"
LOG_FILE = os.path.join(DATA_FOLDER, "submissions.csv")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model file not found. Please make sure model/clothing_model.keras exists."
    )

model = tf.keras.models.load_model(MODEL_PATH)
CLASS_NAMES = ["recyclable", "sellable", "unusable"]


# ---------------------------
# FILE VALIDATION
# ---------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def create_unique_filename(filename):
    safe_name = secure_filename(filename)
    ext = safe_name.rsplit(".", 1)[1].lower()
    unique_id = uuid.uuid4().hex[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{timestamp}_{unique_id}.{ext}"


# ---------------------------
# CSV LOGGING
# ---------------------------
def log_submission(
    filename,
    label,
    purpose,
    notes,
    ai_prediction,
    final_prediction,
    confidence,
    defect_analysis,
    price_data
):
    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "filename",
                "manual_label",
                "purpose",
                "notes",
                "original_ai_prediction",
                "final_prediction",
                "confidence",
                "has_defects",
                "defect_type",
                "severity",
                "condition",
                "min_price",
                "max_price"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            filename,
            label,
            purpose,
            notes,
            ai_prediction,
            final_prediction,
            round(confidence, 4),
            defect_analysis["has_defects"],
            defect_analysis["defect_type"],
            defect_analysis["severity"],
            price_data["condition"],
            price_data["min_price"],
            price_data["max_price"]
        ])


# ---------------------------
# AI IMAGE PREDICTION
# ---------------------------
def predict_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((224, 224))

    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    index = np.argmax(preds)

    return CLASS_NAMES[index], float(preds[index])


# ---------------------------
# IMAGE QUALITY CHECK
# ---------------------------
def check_image_quality(path):
    try:
        img = Image.open(path).convert("RGB")
        img_array = np.array(img)

        brightness = np.mean(img_array)

        gray = np.mean(img_array, axis=2)
        sharpness = np.var(gray)

        too_dark = brightness < 60
        too_blurry = sharpness < 80

        if too_dark and too_blurry:
            return {
                "is_good": False,
                "message": "Image is too dark and blurry. Please upload a clearer photo."
            }

        if too_dark:
            return {
                "is_good": False,
                "message": "Image is too dark. Please upload a brighter photo."
            }

        if too_blurry:
            return {
                "is_good": False,
                "message": "Image is blurry. Please upload a clearer photo."
            }

        return {
            "is_good": True,
            "message": "Image quality looks acceptable."
        }

    except Exception:
        return {
            "is_good": False,
            "message": "Could not assess image quality."
        }


# ---------------------------
# DEFECT DETECTION
# ---------------------------
def detect_tears_and_stains(path):
    img = Image.open(path).convert("RGB")
    img_array = np.array(img)

    gray = np.mean(img_array, axis=2)

    gx, gy = np.gradient(gray)
    edge_score = np.mean(np.sqrt(gx ** 2 + gy ** 2))

    hsv = np.array(img.convert("HSV"))
    saturation = hsv[:, :, 1] / 255.0
    sat_anomaly = np.mean(saturation > 0.7)

    if edge_score < 25 and sat_anomaly < 0.10:
        return {
            "severity": "none",
            "has_defects": False,
            "defect_type": "None"
        }

    if edge_score < 35:
        return {
            "severity": "minor",
            "has_defects": True,
            "defect_type": "Minor defects"
        }

    if edge_score < 50:
        return {
            "severity": "moderate",
            "has_defects": True,
            "defect_type": "Moderate defects"
        }

    return {
        "severity": "severe",
        "has_defects": True,
        "defect_type": "Severe defects"
    }


# ---------------------------
# FINAL DECISION
# ---------------------------
def decide_final_classification(ai_prediction, defect_analysis):
    severity = defect_analysis["severity"]

    if severity == "none":
        return ai_prediction

    if severity == "minor":
        if ai_prediction == "unusable":
            return "recyclable"
        return ai_prediction

    if severity == "moderate":
        return "recyclable"

    if severity == "severe":
        return "unusable"

    return ai_prediction


# ---------------------------
# PRICE + CONDITION
# ---------------------------
def predict_price_range(final_prediction, severity):
    if final_prediction == "unusable":
        return {
            "condition": "poor",
            "min_price": 0,
            "max_price": 0
        }

    if final_prediction == "recyclable":
        return {
            "condition": "fair",
            "min_price": 1,
            "max_price": 4
        }

    if severity == "none":
        return {
            "condition": "good",
            "min_price": 8,
            "max_price": 15
        }

    if severity == "minor":
        return {
            "condition": "fair",
            "min_price": 5,
            "max_price": 10
        }

    return {
        "condition": "poor",
        "min_price": 3,
        "max_price": 6
    }


# ---------------------------
# RESULT EXPLANATION
# ---------------------------
def generate_result_explanation(final_prediction, severity, confidence):
    if confidence < 0.70:
        return "The AI confidence is low, so this item may need manual review."

    if final_prediction == "sellable" and severity == "none":
        return "Clean item with no major visible defects, suitable for resale."

    if final_prediction == "sellable" and severity == "minor":
        return "Item appears usable with only light visible wear."

    if final_prediction == "recyclable":
        return "Visible wear or damage detected, so the item is more suitable for recycling."

    if final_prediction == "unusable":
        return "Severe damage detected, so the item is not suitable for resale."

    return "The item has been assessed based on AI prediction and visible condition."


# ---------------------------
# ROUTES
# ---------------------------
@app.route("/")
def index():
    session.clear()
    return render_template("home.html")


@app.route("/step1", methods=["GET", "POST"])
def step1():
    if request.method == "POST":
        file = request.files.get("photo")

        if not file or file.filename == "":
            flash("No photo selected. Please upload an image.")
            return redirect(url_for("step1"))

        if not allowed_file(file.filename):
            flash("Invalid file type. Please upload PNG, JPG, JPEG, or WEBP.")
            return redirect(url_for("step1"))

        filename = create_unique_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        quality = check_image_quality(path)

        if not quality["is_good"]:
            try:
                os.remove(path)
            except OSError:
                pass

            flash(quality["message"])
            return redirect(url_for("step1"))

        session["filename"] = filename
        return redirect(url_for("step2"))

    return render_template("step1.html")


@app.route("/step2", methods=["GET", "POST"])
def step2():
    if "filename" not in session:
        flash("Please upload a photo first.")
        return redirect(url_for("step1"))

    if request.method == "POST":
        label = request.form.get("label", "")
        session["label"] = label if label else "Not provided"
        return redirect(url_for("step3"))

    return render_template("step2.html")


@app.route("/step3", methods=["GET", "POST"])
def step3():
    if "filename" not in session:
        flash("Please upload a photo first.")
        return redirect(url_for("step1"))

    if request.method == "POST":
        purpose = request.form.get("purpose", "")
        session["purpose"] = purpose if purpose else "Not specified"
        return redirect(url_for("step4"))

    return render_template("step3.html")


@app.route("/step4", methods=["GET", "POST"])
def step4():
    if "filename" not in session:
        flash("Please upload a photo first.")
        return redirect(url_for("step1"))

    if request.method == "POST":
        notes = request.form.get("notes", "")
        session["notes"] = notes if notes else "None"
        return redirect(url_for("submit_analysis"))

    return render_template("step4.html")


@app.route("/submit", methods=["GET"])
def submit_analysis():
    if "filename" not in session:
        flash("Please upload a photo first.")
        return redirect(url_for("step1"))

    filename = session.get("filename")
    label = session.get("label", "Not provided")
    purpose = session.get("purpose", "Not specified")
    notes = session.get("notes", "None")

    path = os.path.join(UPLOAD_FOLDER, filename)

    image_quality = check_image_quality(path)
    ai_prediction, confidence = predict_image(path)
    defect_analysis = detect_tears_and_stains(path)
    final_prediction = decide_final_classification(ai_prediction, defect_analysis)
    price_data = predict_price_range(final_prediction, defect_analysis["severity"])

    result_explanation = generate_result_explanation(
        final_prediction,
        defect_analysis["severity"],
        confidence
    )

    low_confidence = confidence < 0.70

    log_submission(
        filename=filename,
        label=label,
        purpose=purpose,
        notes=notes,
        ai_prediction=ai_prediction,
        final_prediction=final_prediction,
        confidence=confidence,
        defect_analysis=defect_analysis,
        price_data=price_data
    )

    return render_template(
        "result.html",
        filename=filename,
        label=label,
        ai_prediction=ai_prediction,
        prediction=final_prediction,
        confidence=confidence,
        defect_analysis=defect_analysis,
        price_data=price_data,
        condition_assessment=price_data["condition"],
        notes=notes,
        purpose=purpose,
        label_match="Yes" if label == final_prediction else "No",
        low_confidence=low_confidence,
        result_explanation=result_explanation,
        image_quality=image_quality
    )


if __name__ == "__main__":
    app.run(debug=True)
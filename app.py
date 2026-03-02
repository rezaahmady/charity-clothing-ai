import os
import csv
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_PATH = os.path.join(DATA_DIR, "submissions.csv")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-secret-key"


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ensure_log_header():
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_utc", "filename", "manual_label", "notes"])


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/upload")
def upload():
    if "photo" not in request.files:
        flash("No file part found.")
        return redirect(url_for("index"))

    file = request.files["photo"]
    manual_label = request.form.get("label", "").strip()
    notes = request.form.get("notes", "").strip()

    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("File type not allowed. Please upload PNG/JPG/JPEG/WEBP.")
        return redirect(url_for("index"))

    safe_name = secure_filename(file.filename)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    saved_name = f"{timestamp}_{safe_name}"
    save_path = os.path.join(UPLOAD_DIR, saved_name)
    file.save(save_path)

    ensure_log_header()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.utcnow().isoformat(), saved_name, manual_label, notes])

    return render_template("result.html", filename=saved_name, label=manual_label, notes=notes)


if __name__ == "__main__":
    app.run(debug=True)
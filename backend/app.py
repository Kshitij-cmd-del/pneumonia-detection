"""
PneumoScan AI — Backend API
Flask server for chest X-ray pneumonia classification using a pre-trained ResNet50 model.
Includes: Authentication, Grad-CAM heatmaps, PDF reports, prediction history.
"""

import os
import io
import uuid
import base64
import json
import numpy as np
from datetime import datetime
from functools import wraps
from PIL import Image as PILImage

from flask import Flask, request, jsonify, send_from_directory, send_file, session
from flask_cors import CORS
from flask_login import LoginManager, UserMixin, login_user, logout_user, current_user, login_required

import bcrypt

from database import init_db, create_user, get_user_by_email, get_user_by_id
from database import save_prediction, get_user_predictions, get_prediction_by_id, delete_prediction

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "model", "final_pneumonia_model.h5"),
)
TARGET_SIZE = (224, 224)
MEDICAL_THRESHOLD = 0.40
STANDARD_THRESHOLD = 0.50
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend", "images", "samples")

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend"),
    static_url_path="",
)
app.secret_key = os.environ.get("SECRET_KEY", "pneumoscan-dev-secret-key-change-in-prod")
CORS(app, supports_credentials=True)

# Flask-Login setup
login_manager = LoginManager()
login_manager.init_app(app)


class User(UserMixin):
    def __init__(self, id, name, email):
        self.id = id
        self.name = name
        self.email = email


@login_manager.user_loader
def load_user(user_id):
    row = get_user_by_id(int(user_id))
    if row:
        return User(row["id"], row["name"], row["email"])
    return None


@login_manager.unauthorized_handler
def unauthorized():
    return jsonify({"error": "Authentication required"}), 401


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
model = None
demo_mode = False
tf = None

def load_model():
    global model, demo_mode, tf
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as _tf
            tf = _tf
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"✅ Model loaded from {MODEL_PATH}")
        except Exception as e:
            print(f"⚠️  Failed to load model: {e}")
            demo_mode = True
    else:
        print(f"⚠️  Model file not found at {MODEL_PATH} — running in DEMO mode")
        demo_mode = True

load_model()

# Initialize database
init_db()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Replicate the notebook's exact preprocessing pipeline."""
    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(TARGET_SIZE, PILImage.LANCZOS)
    x = np.array(img, dtype=np.float32)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)
    return x


def run_prediction(x: np.ndarray, threshold: float):
    """Run inference and apply threshold logic."""
    if demo_mode:
        raw_score = float(np.random.default_rng().uniform(0.05, 0.95))
    else:
        prediction = model.predict(x, verbose=0)
        raw_score = float(prediction[0][0])

    if raw_score > threshold:
        label = "PNEUMONIA"
        confidence = round(raw_score * 100, 2)
    else:
        label = "NORMAL"
        confidence = round((1 - raw_score) * 100, 2)

    return {
        "label": label,
        "confidence": confidence,
        "raw_score": round(raw_score, 4),
        "threshold": threshold,
        "demo_mode": demo_mode,
    }


def save_uploaded_image(image_bytes: bytes, prefix: str = "xray") -> str:
    """Save uploaded image and return the filename."""
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(UPLOAD_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(image_bytes)
    return filename


def generate_gradcam(image_bytes: bytes) -> str:
    """Generate Grad-CAM heatmap and return as base64 PNG string."""
    if demo_mode or tf is None:
        # Return a placeholder gradient for demo mode
        img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB").resize(TARGET_SIZE)
        arr = np.array(img)
        # Create a fake heatmap overlay
        heatmap = np.zeros(TARGET_SIZE, dtype=np.uint8)
        cy, cx = TARGET_SIZE[0] // 2, TARGET_SIZE[1] // 2
        for y in range(TARGET_SIZE[0]):
            for x in range(TARGET_SIZE[1]):
                dist = np.sqrt((y - cy)**2 + (x - cx)**2)
                heatmap[y, x] = max(0, int(255 * (1 - dist / (TARGET_SIZE[0] // 2))))
        # Apply colormap manually
        overlay = np.stack([heatmap, np.zeros_like(heatmap), 255 - heatmap], axis=-1).astype(np.uint8)
        blended = (0.6 * arr + 0.4 * overlay).astype(np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(blended).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # --- Real Grad-CAM ---
    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB").resize(TARGET_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_tensor = tf.expand_dims(img_array, 0)

    # Find the last conv layer in the ResNet50 base
    last_conv_layer = None
    for layer in reversed(model.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                last_conv_layer = layer
                break
        except (AttributeError, RuntimeError):
            continue

    if last_conv_layer is None:
        # Fallback: try to find by name patterns common in ResNet50
        for name in ["conv5_block3_out", "conv5_block3_3_conv", "conv5_block3_3_bn"]:
            try:
                last_conv_layer = model.get_layer(name)
                break
            except ValueError:
                continue

    if last_conv_layer is None:
        # If still not found, return original image
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # Build grad model
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[last_conv_layer.output, model.output]
    )

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap = heatmap.numpy()

    # Resize heatmap to image size
    heatmap_img = PILImage.fromarray((heatmap * 255).astype(np.uint8))
    heatmap_img = heatmap_img.resize(TARGET_SIZE, PILImage.LANCZOS)
    heatmap_arr = np.array(heatmap_img)

    # Create color overlay (blue-to-red)
    colored = np.zeros((*TARGET_SIZE, 3), dtype=np.uint8)
    colored[:, :, 0] = heatmap_arr  # Red channel
    colored[:, :, 2] = 255 - heatmap_arr  # Blue channel

    # Blend with original
    original = np.array(img)
    blended = (0.6 * original + 0.4 * colored).astype(np.uint8)

    buf = io.BytesIO()
    PILImage.fromarray(blended).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def save_heatmap_image(b64_data: str, prefix: str = "heatmap") -> str:
    """Save a base64 heatmap image to disk. Returns filename."""
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(UPLOAD_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(base64.b64decode(b64_data))
    return filename


# ---------------------------------------------------------------------------
# Routes — Static
# ---------------------------------------------------------------------------

@app.route("/")
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "demo_mode": demo_mode,
    })


# ---------------------------------------------------------------------------
# Routes — Authentication
# ---------------------------------------------------------------------------

@app.route("/auth/register", methods=["POST"])
def register():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not name or not email or not password:
        return jsonify({"error": "Name, email, and password are required"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    # Check if email already exists
    if get_user_by_email(email):
        return jsonify({"error": "An account with this email already exists"}), 409

    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    uid = create_user(name, email, hashed)

    user = User(uid, name, email)
    login_user(user, remember=True)

    return jsonify({"message": "Account created", "user": {"id": uid, "name": name, "email": email}}), 201


@app.route("/auth/login", methods=["POST"])
def login():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    row = get_user_by_email(email)
    if not row or not bcrypt.checkpw(password.encode("utf-8"), row["password"].encode("utf-8")):
        return jsonify({"error": "Invalid email or password"}), 401

    user = User(row["id"], row["name"], row["email"])
    login_user(user, remember=True)

    return jsonify({"message": "Logged in", "user": {"id": row["id"], "name": row["name"], "email": row["email"]}})


@app.route("/auth/logout", methods=["POST"])
def logout():
    logout_user()
    return jsonify({"message": "Logged out"})


@app.route("/auth/me", methods=["GET"])
def me():
    if current_user.is_authenticated:
        return jsonify({"user": {"id": current_user.id, "name": current_user.name, "email": current_user.email}})
    return jsonify({"user": None})


# ---------------------------------------------------------------------------
# Routes — Prediction
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Only JPEG and PNG are accepted."}), 400

    threshold_mode = request.form.get("threshold", "medical").lower()
    threshold = MEDICAL_THRESHOLD if threshold_mode == "medical" else STANDARD_THRESHOLD

    try:
        image_bytes = file.read()
        x = preprocess_image(image_bytes)
        result = run_prediction(x, threshold)

        # Generate Grad-CAM
        heatmap_b64 = generate_gradcam(image_bytes)
        result["heatmap"] = heatmap_b64

        # Save to history if user is logged in
        pred_id = None
        if current_user.is_authenticated:
            img_filename = save_uploaded_image(image_bytes)
            hm_filename = save_heatmap_image(heatmap_b64)
            pred_id = save_prediction(
                user_id=current_user.id,
                label=result["label"],
                confidence=result["confidence"],
                raw_score=result["raw_score"],
                threshold=result["threshold"],
                image_path=img_filename,
                heatmap_path=hm_filename,
            )
        result["prediction_id"] = pred_id

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Routes — History
# ---------------------------------------------------------------------------

@app.route("/history", methods=["GET"])
@login_required
def history():
    preds = get_user_predictions(current_user.id)
    return jsonify({"predictions": preds})


@app.route("/history/<int:pred_id>", methods=["DELETE"])
@login_required
def delete_history(pred_id):
    pred = get_prediction_by_id(pred_id)
    if not pred or pred["user_id"] != current_user.id:
        return jsonify({"error": "Not found"}), 404

    # Delete associated files
    for fpath in [pred.get("image_path"), pred.get("heatmap_path")]:
        if fpath:
            full = os.path.join(UPLOAD_DIR, fpath)
            if os.path.exists(full):
                os.remove(full)

    delete_prediction(pred_id, current_user.id)
    return jsonify({"message": "Deleted"})


# ---------------------------------------------------------------------------
# Routes — Uploads (serve saved images)
# ---------------------------------------------------------------------------

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ---------------------------------------------------------------------------
# Routes — Samples
# ---------------------------------------------------------------------------

@app.route("/samples", methods=["GET"])
def list_samples():
    """List available sample X-ray images."""
    if not os.path.exists(SAMPLES_DIR):
        return jsonify({"samples": []})
    samples = []
    for f in sorted(os.listdir(SAMPLES_DIR)):
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            label = "Normal" if "normal" in f.lower() else "Pneumonia"
            samples.append({"filename": f, "url": f"/images/samples/{f}", "label": label})
    return jsonify({"samples": samples})


# ---------------------------------------------------------------------------
# Routes — PDF Report
# ---------------------------------------------------------------------------

@app.route("/report/<int:pred_id>", methods=["GET"])
@login_required
def download_report(pred_id):
    pred = get_prediction_by_id(pred_id)
    if not pred or pred["user_id"] != current_user.id:
        return jsonify({"error": "Not found"}), 404

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm, inch
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=20*mm, bottomMargin=20*mm)
        styles = getSampleStyleSheet()

        # Custom styles
        title_style = ParagraphStyle("Title2", parent=styles["Title"],
                                     textColor=HexColor("#0ea5e9"), fontSize=22)
        subtitle_style = ParagraphStyle("Subtitle2", parent=styles["Normal"],
                                        textColor=HexColor("#64748b"), fontSize=10, alignment=TA_CENTER)
        heading_style = ParagraphStyle("Heading", parent=styles["Heading2"],
                                       textColor=HexColor("#1e293b"), fontSize=14)
        body_style = ParagraphStyle("Body2", parent=styles["Normal"],
                                     fontSize=11, leading=16)
        disclaimer_style = ParagraphStyle("Disc", parent=styles["Normal"],
                                           fontSize=8, textColor=HexColor("#94a3b8"),
                                           leading=12)

        elements = []

        # Header
        elements.append(Paragraph("PneumoScan AI", title_style))
        elements.append(Paragraph("Chest X-Ray Analysis Report", subtitle_style))
        elements.append(Spacer(1, 8*mm))

        # Patient info
        elements.append(Paragraph("Report Details", heading_style))
        info_data = [
            ["Patient:", current_user.name],
            ["Date:", pred["created"]],
            ["Report ID:", f"PSA-{pred['id']:06d}"],
        ]
        info_table = Table(info_data, colWidths=[80, 300])
        info_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(info_table)
        elements.append(Spacer(1, 6*mm))

        # Diagnosis
        elements.append(Paragraph("Diagnosis", heading_style))
        label_color = "#ef4444" if pred["label"] == "PNEUMONIA" else "#22c55e"
        elements.append(Paragraph(
            f'<font color="{label_color}" size="18"><b>{pred["label"]}</b></font>',
            ParagraphStyle("diag", parent=body_style, alignment=TA_CENTER)
        ))
        elements.append(Spacer(1, 3*mm))

        result_data = [
            ["Confidence:", f"{pred['confidence']}%"],
            ["Raw Score:", str(pred["raw_score"])],
            ["Threshold:", str(pred["threshold"])],
        ]
        result_table = Table(result_data, colWidths=[100, 200])
        result_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        elements.append(result_table)
        elements.append(Spacer(1, 6*mm))

        # X-ray image
        if pred.get("image_path"):
            img_path = os.path.join(UPLOAD_DIR, pred["image_path"])
            if os.path.exists(img_path):
                elements.append(Paragraph("Uploaded X-Ray", heading_style))
                elements.append(RLImage(img_path, width=60*mm, height=60*mm))
                elements.append(Spacer(1, 4*mm))

        # Heatmap
        if pred.get("heatmap_path"):
            hm_path = os.path.join(UPLOAD_DIR, pred["heatmap_path"])
            if os.path.exists(hm_path):
                elements.append(Paragraph("Grad-CAM Heatmap", heading_style))
                elements.append(Paragraph(
                    "Highlighted regions show areas that contributed most to the diagnosis.",
                    ParagraphStyle("hm_desc", parent=body_style, fontSize=9, textColor=HexColor("#64748b"))
                ))
                elements.append(RLImage(hm_path, width=60*mm, height=60*mm))
                elements.append(Spacer(1, 6*mm))

        # Disclaimer
        elements.append(Spacer(1, 10*mm))
        elements.append(Paragraph(
            "<b>Medical Disclaimer:</b> This report is generated by an AI research tool and is NOT a substitute "
            "for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.",
            disclaimer_style
        ))

        doc.build(elements)
        buf.seek(0)

        return send_file(
            buf,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"PneumoScan_Report_{pred['id']:06d}.pdf",
        )
    except Exception as e:
        return jsonify({"error": f"Report generation failed: {str(e)}"}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=True)

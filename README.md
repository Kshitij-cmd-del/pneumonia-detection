# PneumoScan AI — Chest X-Ray Pneumonia Detection

AI-powered web application that classifies chest X-ray images as **Normal** or **Pneumonia** using a fine-tuned ResNet50 deep learning model.

## Features

- 🧠 **ResNet50-based classification** with ImageNet pre-trained weights
- 🩺 **Medical safety threshold (40%)** to minimize missed diagnoses
- 📤 **Drag-and-drop** image upload with instant preview
- 📊 **Animated confidence gauge** with detailed results
- 🎨 **Premium dark medical UI** with glassmorphism design
- 🐳 **Docker-ready** for containerized deployment
- ⚡ **Demo mode** — works without a model file for testing

## Prerequisites

- Python 3.10+
- pip
- (Optional) Docker & Docker Compose

## Quick Start — Local Development

### 1. Install dependencies

```bash
cd "pneumonia detection"
pip install -r backend/requirements.txt
```

### 2. Add your model file

Place `final_pneumonia_model.h5` in the `backend/model/` directory:

```
backend/model/final_pneumonia_model.h5
```

> **Note:** If the model file is missing, the app runs in **demo mode** with simulated predictions.

### 3. Start the server

```bash
python backend/app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

## Docker Deployment

```bash
# Build and run
docker-compose up --build

# Or with plain Docker
docker build -t pneumoscan .
docker run -p 5000:5000 -v ./backend/model:/app/backend/model pneumoscan
```

## API Reference

### `GET /health`

Returns model load status.

```json
{ "status": "ok", "model_loaded": true, "demo_mode": false }
```

### `POST /predict`

Upload an X-ray image for classification.

| Field | Type | Description |
|-------|------|-------------|
| `file` | File | JPEG or PNG image (required) |
| `threshold` | String | `"medical"` (0.40) or `"standard"` (0.50). Default: `"medical"` |

**Response:**

```json
{
  "label": "PNEUMONIA",
  "confidence": 87.32,
  "raw_score": 0.8732,
  "threshold": 0.4,
  "demo_mode": false
}
```

## Project Structure

```
├── backend/
│   ├── app.py               # Flask API server
│   ├── requirements.txt     # Python dependencies
│   └── model/               # Place .h5 model file here
├── frontend/
│   ├── index.html            # Main UI
│   ├── css/styles.css        # Design system
│   └── js/app.js             # Upload & display logic
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## ⚠️ Medical Disclaimer

PneumoScan AI is a **research demonstration tool** and is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

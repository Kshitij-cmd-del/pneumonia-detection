FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Create model directory (user mounts volume with .h5 file)
RUN mkdir -p backend/model

ENV MODEL_PATH=/app/backend/model/final_pneumonia_model.h5
ENV PORT=5000

EXPOSE 5000

CMD ["gunicorn", "--chdir", "backend", "app:app", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "120"]

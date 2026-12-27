FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LDIS_BACKEND=auto
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Optional: uncomment to bake in the Transformer / LLM extras (large image)
# COPY requirements-transformers.txt .
# RUN pip install --no-cache-dir -r requirements-transformers.txt

COPY . .
RUN python -m ldis train

EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "2", "--timeout", "120", "ldis.api:create_app()"]

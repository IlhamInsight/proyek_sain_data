FROM python:3.10-slim

WORKDIR /app
ENV TORCH_HOME=/app/.torch_cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IOT_WEB_PORT=8034

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    openssl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --default-timeout=120 -r requirements.txt && \
    python -c "from torchvision import models; models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1); models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)"

COPY . .

EXPOSE 8034

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os,ssl,urllib.request; s='https' if os.getenv('RAPIIN_HTTPS','').lower() in ('1','true','yes') else 'http'; urllib.request.urlopen(f'{s}://127.0.0.1:8034/health', context=ssl._create_unverified_context(), timeout=4)" || exit 1

CMD ["python", "modul_iot/app_esp32.py"]

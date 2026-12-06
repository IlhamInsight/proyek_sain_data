FROM python:3.10-slim

WORKDIR /app
ENV TORCH_HOME=/app/.torch_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "from torchvision import models; models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1); models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)"

COPY . .

EXPOSE 8016

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8016"]

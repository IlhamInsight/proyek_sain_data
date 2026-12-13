FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --default-timeout=120 -r requirements.txt

COPY app.py .
COPY .streamlit ./.streamlit
COPY standalone_streamlit_app/models ./models
COPY standalone_streamlit_app/prepared_data ./prepared_data
COPY standalone_streamlit_app/sampling_geojson ./sampling_geojson

EXPOSE 8061

CMD ["streamlit", "run", "app.py", "--server.port=8061", "--server.address=0.0.0.0", "--server.headless=true"]


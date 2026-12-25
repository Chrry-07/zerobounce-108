FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py triage.py api.py zerobounce.py test_triage.py test_api.py ./
COPY data ./data
COPY outputs ./outputs
COPY ui ./ui

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

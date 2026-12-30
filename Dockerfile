FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY README.md requirements.txt pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps -e .

COPY .streamlit/ ./.streamlit/

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data /app/outputs \
    && chown -R app:app /app/data /app/outputs

USER app

EXPOSE 8000 8501

CMD ["uvicorn", "coordinated_influence_detector.api:app", "--host", "0.0.0.0", "--port", "8000"]

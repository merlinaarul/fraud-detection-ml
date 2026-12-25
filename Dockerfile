FROM python:3.11-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache -r requirements-api.txt
COPY src/api/ src/api/
COPY artifacts/ artifacts/
EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

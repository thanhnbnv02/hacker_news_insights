FROM python:3.12-slim

# Build from the project root:
#   docker build -f api-frontend/Dockerfile -t hn-api .

WORKDIR /app

# Install only what the API needs
RUN pip install --no-cache-dir "fastapi>=0.165.0" "uvicorn>=0.55.0"

# Copy the API code
COPY api-frontend/api-builder.py ./

EXPOSE 8000

CMD ["uvicorn", "api-builder:app", "--host", "0.0.0.0", "--port", "8000"]

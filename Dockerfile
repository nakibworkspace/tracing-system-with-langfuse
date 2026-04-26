FROM python:3.11-slim

WORKDIR /app

# Set PYTHONPATH so Python finds /app as the package root
ENV PYTHONPATH=/app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the ENTIRE project structure (not just src/)
# This ensures __init__.py and package structure is preserved
COPY . .

# Create cache directory
RUN mkdir -p /.cache && chmod 777 /.cache

EXPOSE 8000

# Run uvicorn from /app directory with explicit python path
CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
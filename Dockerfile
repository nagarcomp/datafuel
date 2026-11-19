FROM python:3.11-slim

LABEL maintainer="nagarcomp@gmail.com"
LABEL description="DataFuel — CIFAR-100 HPC Data Pipeline Benchmark"

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/        ./src/
COPY profiling/  ./profiling/
COPY benchmark/  ./benchmark/
COPY visualise/  ./visualise/

# Create data and results directories
RUN mkdir -p data results/raw results/plots

# Default: run the full benchmark suite
CMD ["python", "-m", "benchmark.run_all", "--batches", "100"]

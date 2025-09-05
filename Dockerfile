FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn9-runtime

# Working directory inside the container
WORKDIR /workspace

# Install Python dependencies (torch is preinstalled in base image)
COPY src/requirements.txt /workspace/src/requirements.txt
RUN pip install --upgrade pip && \
    pip install -r /workspace/src/requirements.txt

# Copy the full repo (after deps to leverage Docker layer caching)
COPY . /workspace

# Ensure our source is importable
ENV PYTHONPATH=/workspace/src

# Optional: make CUDA algorithms deterministic
ENV CUBLAS_WORKSPACE_CONFIG=:16:8

# Default command (can be overridden)
CMD ["python", "-m", "pct.cli.run_benchmark", "--device", "cuda", "--epochs", "10", "--steps_per_epoch", "100"]


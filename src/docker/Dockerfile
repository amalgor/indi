FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY . /app
RUN pip install -r requirements.txt
ENV CUBLAS_WORKSPACE_CONFIG=:16:8
CMD ["python", "-m", "pct.cli.run_benchmark", "--device", "cpu", "--epochs", "2", "--steps_per_epoch", "50"]

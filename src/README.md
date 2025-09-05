# P/C/σ Benchmark Starter (PyTorch, T1)

This is a minimal, runnable scaffold for the T1 (precision conflict) benchmark of the P/C/σ framework.

## Quickstart
```bash
pip install -r requirements.txt
python -m pct.cli.run_benchmark --device cpu --epochs 2 --steps_per_epoch 50
```

You should see epoch-wise logs with `loss`, `acc`, `I`, `P` in `runs/T1/log.jsonl`.

## Structure
- `pct/core/*`: generative model (GRU), renderer (linear), attribution gate, availability proxy, losses.
- `pct/benches/tasks/precision_conflict.py`: T1 task (self/other probe under conflicts).
- `pct/engine/train.py`: training loop with total loss `D`.
- `pct/cli/run_benchmark.py`: CLI entry.

## Notes
- The attribution intensity `I` is produced by a simple policy network; replace with your policy/actor as needed.
- Availability proxy is a simple normalized variance; swap with a better proxy if required.
- Everything is kept deliberately simple and deterministic-friendly.

## CLI options
- Attribution/ablation:
  - `--alpha <float>`: SelfGate strength (>=0, default 1.0).
  - `--I_const <0..1>`: Use constant `I` instead of learned policy (e.g., `--I_const 1` for A1 ablation).
- Loss weights:
  - `--lam1 --lam2 --lam3 -p`: control terms of total loss `D`.

## Ablations
- Quick ablation run for constant intensities:
```bash
python -m pct.cli.run_ablation --device cpu --epochs 2 --steps_per_epoch 50 --include_learned --I_list 0 1
```
Logs are saved under `runs/T1/ablations/*` with a short summary printed at the end.

## Compare runs
Aggregate multiple runs into a Markdown summary:
```bash
python -m pct.cli.compare_runs runs/T1 runs/T1/ablations/learned_I runs/T1/ablations/I_1.00 --out comparison_T1.md
```
This writes high-level trends (first/last/best/Δ) per metric.

## GPU Docker (RTX 3090/1080Ti)
Build and run with NVIDIA GPUs enabled.

1) Install NVIDIA Container Toolkit on the host (Ubuntu):
```bash
sudo apt-get update && sudo apt-get install -y nvidia-driver-535
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

2) Build image from repo root:
```bash
docker build -t pct_t1 .
```

3) Verify GPU inside container:
```bash
docker run --rm --gpus all -it pct_t1 python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

4) Run benchmark on GPU (mount code to persist logs):
```bash
docker run --rm --gpus all -it -v $PWD:/workspace -w /workspace \
  pct_t1 python -m pct.cli.run_benchmark --device cuda --epochs 100 --steps_per_epoch 200 \
  --T 64 --m 8 --k 32 --d 64 --logdir runs/T1/exp_learnedI_cuda
```

5) Ablations (I≡1, I≡0):
```bash
docker run --rm --gpus all -it -v $PWD:/workspace -w /workspace \
  pct_t1 python -m pct.cli.run_benchmark --device cuda --epochs 100 --steps_per_epoch 200 \
  --T 64 --m 8 --k 32 --d 64 --I_const 1 --logdir runs/T1/exp_I1_cuda

docker run --rm --gpus all -it -v $PWD:/workspace -w /workspace \
  pct_t1 python -m pct.cli.run_benchmark --device cuda --epochs 100 --steps_per_epoch 200 \
  --T 64 --m 8 --k 32 --d 64 --I_const 0 --logdir runs/T1/exp_I0_cuda
```

6) Compose alternative (runs with GPUs):
```bash
docker compose up --build
```
Adjust the command and flags in `docker-compose.yml` as needed.

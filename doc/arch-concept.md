ниже — компактная, «инженерная» архитектура, на которой можно сразу запускать бенчмарки (T1–T4) для нашей триады $P/C/\sigma$, без философии — только типы, модули, API и циклы.

---

# 0) Техстек (референс)

* Python 3.11, PyTorch ≥ 2.3 (или JAX — по флагу), NumPy, SciPy.
* Конфиги: Hydra/OmegaConf.
* Логи/метрики: MLflow или локальный JSONL + TensorBoard (плагинно).
* Тесты: pytest.
* Контейнер: Docker + Makefile (опционально).

---

# 1) Дерево проекта

```
pct/                              # package: Phenomenal-Content-Attribution Toolkit
  __init__.py
  core/
    generative.py                 # p(y_t|z_t), p(z_t|z_{t-1}), amortized q(z_t|y_1:t)
    renderer.py                   # rho: z_t -> C_t
    attribution.py                # sigma: C_t,I_t -> C_t~, g(I_t) precision
    availability.py               # A(y_1:t) -> P_hat_t, estimators & proxies
    losses.py                     # D_t = λ1 R(I_t) + λ2 V(C_t~) + λ3 L_task
    policies.py                   # policy over I_t (actor-critic / bandit)
    types.py                      # TypedDicts/Protocol: Batch, StepOut, Metrics
  benches/
    tasks/
      precision_conflict.py       # T1
      affective_interference.py   # T2
      ownership_mismatch.py       # T3
      dual_task_distraction.py    # T4
    datasets/
      synthetic_generators.py     # контролируемые P_t, шумы, «эхи»
      loaders.py                  # DataLoader/iterators
    metrics.py                    # P, I, volatility, ROC-AUC, acc/latency
    baselines/
      no_self_channel.py          # B1
      fixed_I.py                  # B2
      heuristic_attention.py      # B3
    protocols/
      suite.py                    # сценарии, абляции, чек-лист воспроизводимости
  engine/
    train.py                      # LIT loop (Low-Identification Training)
    eval.py                       # оффлайн-оценка, curves, CIs
    ablations.py                  # A1–A4 сценарии
    registry.py                   # фабрики: model/renderer/policy/task по конфигу
    seed.py                       # фиксирование детерминизма/псевдослучайности
    ckpt.py                       # чекпоинты (weights+config+state)
    logging.py                    # JSONL/MLflow/TensorBoard адаптеры
  cli/
    run_benchmark.py              # основной CLI
    run_ablation.py
    export_report.py              # html/md отчёт
  configs/
    defaults.yaml                 # боевая связка
    model/*.yaml                  # размеры, priors
    task/*.yaml                   # T1–T4
    loss/*.yaml                   # λ-параметры, p в R(I)=I^p
    policy/*.yaml                 # actor-critic/epsilon-greedy
    renderer/*.yaml               # класс/параметры ρ
    logging/*.yaml                # бэкенды логов
  tests/
    test_shapes.py
    test_suite_minimal.py
  docker/
    Dockerfile
    Makefile
  README.md
```

---

# 2) Ключевые интерфейсы (Python-псевдокод)

```python
# pct/core/types.py
from typing import Protocol, TypedDict, Mapping
import torch

class Batch(TypedDict):
    y: torch.Tensor            # [B, T, m]
    targets: Mapping[str, torch.Tensor]  # task-specific

class StepOut(TypedDict):
    z: torch.Tensor            # [B, T, k]
    C: torch.Tensor            # [B, T, d]
    C_tilde: torch.Tensor      # [B, T, d]
    P_hat: torch.Tensor        # [B, T, 1]
    I: torch.Tensor            # [B, T, 1]
    aux: dict

class Generative(Protocol):
    def step(self, y_t, z_tm1, precision_self: float) -> torch.Tensor: ...
    def infer(self, y_seq) -> torch.Tensor: ...   # amortized q(z_t|y_1:t)

class Renderer(Protocol):
    def __call__(self, z_seq) -> torch.Tensor: ...  # C_seq

class Attribution(Protocol):
    def gate(self, C_seq, I_seq) -> torch.Tensor: ... # C_tilde
    def precision(self, I_seq) -> torch.Tensor: ...   # g(I)

class AvailabilityEstimator(Protocol):
    def proxy(self, y_seq) -> torch.Tensor: ...    # A_t
    def estimate(self, A_seq) -> torch.Tensor: ... # P_hat_t
```

Нормативная функция потерь (модульная):

```python
# pct/core/losses.py
def reactivity_term(I, p: int = 2):
    return I.pow(p).mean()

def volatility_term(C_tilde, weights=None):
    # дисперсия по признакам/времени с весами
    var = C_tilde.var(dim=(1,2))
    if weights is not None: var = (var * weights).sum(dim=-1)
    return var.mean()

def task_term(task_loss):
    return task_loss.mean()

def D_total(I, C_tilde, task_loss, lam1, lam2, lam3, p=2):
    return lam1*reactivity_term(I, p) + lam2*volatility_term(C_tilde) + lam3*task_term(task_loss)
```

Тренировочная петля LIT:

```python
# pct/engine/train.py
def train_step(batch: Batch, model, renderer, attrib, avail, task, policy_I, optim):
    z = model.infer(batch["y"])
    I = policy_I.sample(z, batch)                  # [B,T,1]
    gI = attrib.precision(I)
    z_adj = model.infer(batch["y"])                # при желании «второй проход» с g(I)
    C  = renderer(z_adj)
    C_tilde = attrib.gate(C, I)
    A  = avail.proxy(batch["y"]); P_hat = avail.estimate(A)

    task_loss, task_metrics = task.loss(z_adj, C_tilde, batch["targets"])
    D = D_total(I, C_tilde, task_loss, **task.lam)
    optim.zero_grad(); D.backward(); optim.step()

    policy_I.update(reward=(-D).detach(), context=z_adj) # улучшение политики I_t
    return {"loss": D.item(), **task_metrics, "P": P_hat.mean().item(), "I": I.mean().item()}
```

---

# 3) Регистры (plug-in фабрики)

```python
# pct/engine/registry.py
from . import generative, renderer, attribution, availability
from pct.benches.tasks import precision_conflict, affective_interference, ownership_mismatch, dual_task_distraction

MODEL_REG = {"ssm": generative.StateSpaceModel, "transformer": generative.TransformerSSM}
RENDER_REG = {"linear": renderer.LinearRho, "cnn": renderer.CNNRho}
ATTR_REG   = {"gate": attribution.SelfGate}
AVAIL_REG  = {"ms_complexity": availability.MultiScaleComplexity}
TASK_REG   = {"T1": precision_conflict.Task, "T2": affective_interference.Task,
              "T3": ownership_mismatch.Task, "T4": dual_task_distraction.Task}
```

---

# 4) Бенчмарки (протоколы, метрики, абляции)

**Задачи**

* **T1 Precision-Conflict**: шумы в self/other-канале → целевая стабильность точности при снижении $\mathbb{E}[I]$.
* **T2 Affective-Interference**: равные по сложности стимулы разной валентности → зафиксировать дискриминацию, снизить volatility.
* **T3 Ownership-Mismatch**: визуо-проприоцептивный конфликт → скорость восстановления.
* **T4 Dual-Task**: главная задача + отвлечения → сохранить accuracy, снизить $\mathcal{V}$.

**Метрики**

* $\widehat{P}$: стабильность и уровень (скользящее окно/квантили).
* $\widehat{I}$: mean, AUC по self/other-пробам.
* $\mathcal{V}$: дисперсия/энергия содержаний (по фичам/времени).
* Task: accuracy, latency, loss.
* $D$: средняя и хвосты (p90).

**Абляции**

* A1: без $\sigma$ (I=1), A2: заморозить $\rho$, A3: случайный $g(\cdot)$, A4: без LIT (только task-loss).

---

# 5) Конфиги (пример)

```yaml
# configs/defaults.yaml
seed: 1337
device: cuda
trainer:
  epochs: 20
  batch_size: 32
  lr: 3e-4
model:
  name: ssm
  k: 64
  m: 128
renderer:
  name: cnn
  d: 256
attribution:
  name: gate
  g_type: exp        # пример: g(I)=exp(alpha*I)
  alpha: 1.0
availability:
  name: ms_complexity
loss:
  lambda1: 1.0
  lambda2: 0.5
  lambda3: 1.0
  p: 2
policy:
  name: actor_critic
  kl_reg: 0.01
task:
  name: T1
  horizon: 256
logging:
  backend: jsonl     # jsonl | mlflow | tensorboard
  dir: runs/T1
```

---

# 6) CLI и сценарии

```bash
# запуск эталонного бенчмарка T1
python -m pct.cli.run_benchmark task.name=T1 renderer.name=cnn attribution.name=gate

# серия абляций
python -m pct.cli.run_ablation task.name=T1 +ablations=[A1,A2,A3,A4]

# экспорт отчёта
python -m pct.cli.export_report runs/T1 --out report_T1.html
```

---

# 7) Контейнер и воспроизводимость

**Dockerfile (эскиз):**

```dockerfile
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY . /app
RUN pip install -e .[bench]  # extras: hydra-core, tensorboard, mlflow (optional)
ENV CUBLAS_WORKSPACE_CONFIG=:16:8  # детерминизм
```

**Makefile (эскиз):**

```makefile
run: ; python -m pct.cli.run_benchmark
abl: ; python -m pct.cli.run_ablation
test: ; pytest -q
```

**Детерминизм:**

* фиксируем `torch.use_deterministic_algorithms(True)`, seed всех генераторов, `CUBLAS_WORKSPACE_CONFIG`, квантуем версии пакетов.

---

# 8) Мини-план тестов

* `test_shapes.py`: согласованность размеров на forward-пути для случайных батчей.
* `test_suite_minimal.py`: «дымовой» прогон T1 на 2 эпохи, проверка что $D$ не растёт; сериализация чекпоинта.

---

# 9) Что можно «подключить» без смены архитектуры

* JAX-бэкэнд для `core/generative.py` по флагу.
* Другие прокси $\widehat{P}$ (LZC, MSE-complexity) — как плагины `availability`.
* Альтернативные политики $I_t$: contextual bandit/soft actor-critic.
* Внешние датасеты (аудио/визуал/видео) — через `benches/datasets/loaders.py`.

---

если хочешь, могу сгенерировать стартовый репозиторий (пустые классы, заглушки, конфиги, Dockerfile, pytest) — скажи, какой бэкэнд (PyTorch/JAX) и какие бенчмарки включать в первый прогон (T1–T4).

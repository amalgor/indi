from typing import Protocol, TypedDict, Mapping, Dict, Any
import torch

class Batch(TypedDict):
    y: torch.Tensor                          # [B, T, m]
    targets: Dict[str, torch.Tensor]         # task-specific

class StepOut(TypedDict):
    z: torch.Tensor                          # [B, T, k]
    C: torch.Tensor                          # [B, T, d]
    C_tilde: torch.Tensor                    # [B, T, d]
    P_hat: torch.Tensor                      # [B, T, 1]
    I: torch.Tensor                          # [B, T, 1]
    aux: Dict[str, Any]

class Generative(Protocol):
    def infer(self, y_seq: torch.Tensor, precision_self: torch.Tensor | None = None) -> torch.Tensor: ...
    # returns z_seq [B, T, k]

class Renderer(Protocol):
    def __call__(self, z_seq: torch.Tensor) -> torch.Tensor: ...  # C_seq [B,T,d]

class Attribution(Protocol):
    def gate(self, C_seq: torch.Tensor, I_seq: torch.Tensor) -> torch.Tensor: ... # [B,T,d]
    def precision(self, I_seq: torch.Tensor) -> torch.Tensor: ...                 # [B,T,1]

class AvailabilityEstimator(Protocol):
    def proxy(self, y_seq: torch.Tensor) -> torch.Tensor: ...    # [B,T,1]
    def estimate(self, A_seq: torch.Tensor) -> torch.Tensor: ... # [B,T,1]

import torch
from torch.utils.data import IterableDataset, DataLoader
from .synthetic_generators import precision_conflict_batch

class PrecisionConflictStream(IterableDataset):
    def __init__(self, T: int, m: int, device='cpu'):
        self.T, self.m, self.device = T, m, device

    def __iter__(self):
        while True:
            batch = precision_conflict_batch(batch_size=32, T=self.T, m=self.m, device=self.device)
            yield batch

def make_loader(T: int, m: int, device='cpu'):
    ds = PrecisionConflictStream(T=T, m=m, device=device)
    return DataLoader(ds, batch_size=None)

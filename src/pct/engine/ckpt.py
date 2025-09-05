import torch, os

def save(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load(path, map_location=None):
    return torch.load(path, map_location=map_location)

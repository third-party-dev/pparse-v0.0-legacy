from pathlib import Path
import torch
root = Path(__file__).resolve().parent.parent
state = {'weight': torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
torch.save(state, root / 'torch.pt')
torch.save(state, root / 'torch-legacy.pt', _use_new_zipfile_serialization=False)

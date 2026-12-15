from ..config import Recipe

SCAFFOLD = """import torch
from torch import nn

class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 16, 3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32 * (input_shape[1] // 4) * (input_shape[2] // 4), num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))

    # Optional: choose "custom" loss to call this.
    def compute_loss(self, logits, targets):
        return nn.functional.cross_entropy(logits, targets)
"""
MLP = """from torch import nn
from math import prod
class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features = nn.Sequential(nn.Flatten(), nn.Linear(prod(input_shape),64),nn.GELU(),nn.Dropout(0.1))
        self.classifier=nn.Linear(64,num_classes)

    def forward(self,x):
        return self.classifier(self.features(x.float()))
"""
TEXT = """from torch import nn
class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features=nn.Embedding(257,32,padding_idx=0)
        self.classifier=nn.Linear(32,num_classes)

    def forward(self,x):
        return self.classifier(self.features(x).mean(1))
"""
SEG = """from torch import nn
class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(input_shape[0],16,3,padding=1),nn.ReLU(),nn.Conv2d(16,32,3,padding=1),nn.ReLU())
        self.classifier=nn.Conv2d(32,num_classes,1)

    def forward(self,x):
        return self.classifier(self.features(x))
"""
NATIVE = {"PetalNet": SCAFFOLD, "MeadowMLP": MLP, "ByteBloom": TEXT, "IrisMask": SEG}


def source_for(model: Recipe) -> str:
    if model.provider == "custom":
        return model.code
    if model.provider == "native":
        if model.name not in NATIVE:
            raise ValueError(f"Unknown native model: {model.name}")
        return NATIVE[model.name]
    # Keep an executable copy of the adapter alongside the exact provider recipe.
    import inspect

    from . import providers

    return f"# {model.provider}: {model.name}\n" + inspect.getsource(providers)

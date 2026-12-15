from torch import nn


class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32 * (input_shape[1] // 4) * (input_shape[2] // 4), num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))

    # Optional: choose "custom" loss to call this.
    def compute_loss(self, logits, targets):
        return nn.functional.cross_entropy(logits, targets)

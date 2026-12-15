from torch import nn


class Model(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        return self.classifier(self.features(x))

    def generate_samples(self, x):
        return self(x).softmax(1)[:, 1:2]

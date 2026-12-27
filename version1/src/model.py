
import torch
import torch.nn as nn

from config import NUM_CLASSES


class AnimalCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Feature Extraction
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Reduce the feature map to 1 x 1
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification Layer
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x


# Model verification
if __name__ == "__main__":

    model = AnimalCNN()

    # Simulate a batch of 32 RGB images
    sample = torch.randn(32, 3, 224, 224)

    model.eval()

    with torch.no_grad():
        output = model(sample)

    print("Output shape:", output.shape)
    print("Model:", model)

    # Count trainable parameters
    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total trainable parameters:", total_params)

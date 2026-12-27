
import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    CLASSES,
    IMAGE_SIZE,
    BATCH_SIZE
)


# Image Transformations
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor()
])


# 2. Dataset Loader Class
class AnimalDataset(Dataset):

    def __init__(self, root_dir, classes, transform=None):

        self.root_dir = root_dir
        self.classes = classes
        self.transform = transform

        # Class-to-index mapping
        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(classes)
        }

        self.image_paths = []
        self.labels = []

        # Collect image paths and labels
        for animal in classes:

            animal_path = os.path.join(
                root_dir,
                animal
            )

            if not os.path.isdir(animal_path):
                raise FileNotFoundError(
                    f"Missing directory for class: {animal_path}"
                )

            for file_name in sorted(os.listdir(animal_path)):

                # Ignore unsupported files
                if not file_name.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue

                file_path = os.path.join(
                    animal_path,
                    file_name
                )

                if not os.path.isfile(file_path):
                    continue

                self.image_paths.append(file_path)

                self.labels.append(
                    self.class_to_idx[animal]
                )

        if len(self.image_paths) == 0:
            raise ValueError(
                f"No images found in {root_dir}"
            )

    # Return total number of images
    def __len__(self):
        return len(self.image_paths)

    # Retrieve one image and its label
    def __getitem__(self, index):

        image_path = self.image_paths[index]
        label = self.labels[index]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label

# 3. Create DataLoaders

def get_dataloaders():

    # Training dataset
    train_dataset = AnimalDataset(
        root_dir=TRAIN_PATH,
        classes=CLASSES,
        transform=transform
    )

    # Validation dataset
    validation_dataset = AnimalDataset(
        root_dir=VALIDATION_PATH,
        classes=CLASSES,
        transform=transform
    )

    # Training DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Validation DataLoader
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, validation_loader
def get_test_dataloader():

    test_dataset = AnimalDataset(
        root_dir=TEST_PATH,
        classes=CLASSES,
        transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return test_loader
# 3. Main Testing Section
if __name__ == "__main__":

    print("PyTorch version:", torch.__version__)

    print("\nChecking dataset paths:")

    print("Training:", os.path.exists(TRAIN_PATH))
    print("Validation:", os.path.exists(VALIDATION_PATH))
    print("Testing:", os.path.exists(TEST_PATH))

    # Create Dataset objects
    train_dataset = AnimalDataset(
        root_dir=TRAIN_PATH,
        classes=CLASSES,
        transform=transform
    )

    validation_dataset = AnimalDataset(
        root_dir=VALIDATION_PATH,
        classes=CLASSES,
        transform=transform
    )

    test_dataset = AnimalDataset(
        root_dir=TEST_PATH,
        classes=CLASSES,
        transform=transform
    )

    # Create DataLoader objects
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Dataset information
    print("\nDataset Information")

    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))
    print("Testing images:", len(test_dataset))

    print("\nClass mapping:", train_dataset.class_to_idx)

    # Class distribution
    print("\nClass Distribution")

    for animal in CLASSES:

        label_index = train_dataset.class_to_idx[animal]

        train_count = train_dataset.labels.count(label_index)
        val_count = validation_dataset.labels.count(label_index)
        test_count = test_dataset.labels.count(label_index)

        print(
            f"{animal}: "
            f"Train={train_count}, "
            f"Validation={val_count}, "
            f"Test={test_count}"
        )

    # Test actual batch
    images, labels = next(iter(train_loader))

    print("\nBatch Verification")

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("Number of training batches:", len(train_loader))
    print("Number of validation batches:", len(validation_loader))
    print("Number of testing batches:", len(test_loader))

    print("\nDataset Loader testing completed.")

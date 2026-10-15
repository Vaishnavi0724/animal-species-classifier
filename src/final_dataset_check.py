
import os
from PIL import Image

# 1. Find the main project folder
project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# 2. Define the three dataset paths
dataset_paths = {
    "train": os.path.join(
        project_path, "dataset", "split", "train"
    ),
    "test": os.path.join(
        project_path, "dataset", "split", "test"
    ),
    "validation": os.path.join(
        project_path, "dataset", "processed_validation_224"
    ),
}

# 3. Define the expected animal classes
expected_classes = [
    "cat",
    "dog",
    "elephant",
    "horse",
    "lion",
]

# 4. Define the required image settings
expected_size = (224, 224)
allowed_extensions = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

# 5. Create counters for the final report
total_images = 0
total_unreadable = 0
total_wrong_size = 0
total_wrong_mode = 0

print("===== FINAL DATASET VERIFICATION =====")

# 6. Check each dataset
for dataset_name, dataset_path in dataset_paths.items():

    print(f"\nChecking {dataset_name.upper()} dataset")

    if not os.path.isdir(dataset_path):
        print("ERROR: Dataset folder not found:", dataset_path)
        continue

    dataset_count = 0

    # Check each expected animal class
    for animal in expected_classes:

        animal_path = os.path.join(
            dataset_path, animal
        )

        if not os.path.isdir(animal_path):
            print(f"ERROR: Missing class folder: {animal}")
            continue

        class_count = 0

        for file_name in os.listdir(animal_path):

            if not file_name.lower().endswith(
                allowed_extensions
            ):
                continue

            image_path = os.path.join(
                animal_path, file_name
            )

            total_images += 1
            dataset_count += 1
            class_count += 1

            try:
                # Open the image and check its properties
                with Image.open(image_path) as image:

                    image.verify()

                # Reopen it after verify() to inspect its properties
                with Image.open(image_path) as image:

                    if image.size != expected_size:
                        total_wrong_size += 1
                        print(
                            "WRONG SIZE:",
                            image_path,
                            image.size
                        )

                    if image.mode != "RGB":
                        total_wrong_mode += 1
                        print(
                            "WRONG COLOR MODE:",
                            image_path,
                            image.mode
                        )

            except Exception as error:
                total_unreadable += 1
                print(
                    "UNREADABLE:",
                    image_path,
                    error
                )

        print(f"{animal}: {class_count} images")

    print(f"Dataset total: {dataset_count}")

# 7. Print the final summary
print("\n===== FINAL SUMMARY =====")
print("Total images checked:", total_images)
print("Unreadable images:", total_unreadable)
print("Images with wrong dimensions:", total_wrong_size)
print("Images not in RGB mode:", total_wrong_mode)

if (
    total_unreadable == 0
    and total_wrong_size == 0
    and total_wrong_mode == 0
    and total_images == 14963
):
    print("RESULT: BASIC VERIFICATION PASSED")
else:
    print("RESULT: REVIEW REQUIRED")


# Diagnostic: inspect validation image dimensions
validation_path = dataset_paths["validation"]

print("\n===== VALIDATION DIMENSION DIAGNOSTIC =====")

shown = 0

for animal in expected_classes:
    animal_path = os.path.join(validation_path, animal)

    if not os.path.isdir(animal_path):
        continue

    for file_name in os.listdir(animal_path):
        if not file_name.lower().endswith(allowed_extensions):
            continue

        image_path = os.path.join(animal_path, file_name)

        try:
            with Image.open(image_path) as image:
                print(
                    f"{animal}/{file_name}: {image.size}"
                )
                shown += 1

        except Exception as error:
            print("Could not inspect:", image_path, error)

        if shown == 10:
            break

    if shown == 10:
        break


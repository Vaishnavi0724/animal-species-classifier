import os
import hashlib

#Find the project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Find dataset path
dataset_paths = {
    "train" : os.path.join(
        project_path, "dataset", "split", "train"
    ),
    "test" : os.path.join(
        project_path, "dataset",  "split", "test"
    ),
    "validation": os.path.join(
    project_path, "dataset", "processed_validation"
    ),
}

#Define allowed image formats
allowed_extensions = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

#Calculate SHA 256 hash for an image
def calculate_hash(image_path):
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as image_file:
        while True:
            chunk = image_file.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()

#Check whether dataset folder exists
for dataset_name, dataset_path in dataset_paths.items():
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_path}"
        )

#Store image hashes and their locations
hash_locations = {}
total_images = 0

for dataset_name, dataset_path in dataset_paths.items():

    print(f"Checking {dataset_name} dataset...")

    for animal in sorted(os.listdir(dataset_path)):

        animal_path = os.path.join(
            dataset_path, animal
        )

        if not os.path.isdir(animal_path):
            continue

        for file_name in sorted(os.listdir(animal_path)):

            if not file_name.lower().endswith(
                allowed_extensions
            ):
                continue

            image_path = os.path.join(
                animal_path, file_name
            )

            image_hash = calculate_hash(image_path)

            hash_locations.setdefault(
                image_hash, []
            ).append(
                (dataset_name, animal, file_name)
            )

            total_images += 1

#Find identical files across different datasets
duplicate_groups = 0
print("\nChecking for data leakage...")

for image_hash, locations in hash_locations.items():

    dataset_found = {
        location[0] for location in locations
    }

    if len(dataset_found) > 1:
        duplicate_groups += 1

        print("\nIdentical image found across datasets:")

        for dataset_name, animal, file_name  in locations:
            print(
                 f" {dataset_name} / {animal} / {file_name}"
            )

#Display the final report
print("\n_____ DATA LEAKAGE CHECK COMPLETED _____")
print("Total images checked:", total_images)
print("Unique image hashes:", len(hash_locations))
print("Cross-dataset duplicate groups:", duplicate_groups)

if duplicate_groups == 0:
    print("No exact cross-dataset duplicates found.")
else:
    print("Review the reported duplicates before training.")



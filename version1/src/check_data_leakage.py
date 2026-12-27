
import os
import hashlib

from config import TRAIN_PATH, VALIDATION_PATH, TEST_PATH


# 1. Calculate SHA-256 hash of an image
def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# 2. Collect image hashes from a dataset folder
def collect_hashes(folder_path):

    hashes = {}

    valid_extensions = (".jpg", ".jpeg", ".png")

    for root, dirs, files in os.walk(folder_path):

        for file_name in files:

            if not file_name.lower().endswith(valid_extensions):
                continue

            image_path = os.path.join(root, file_name)

            image_hash = calculate_hash(image_path)

            hashes.setdefault(image_hash, []).append(image_path)

    return hashes


# 3. Check duplicates within one dataset
def check_internal_duplicates(name, hashes):

    duplicates = {
        image_hash: paths
        for image_hash, paths in hashes.items()
        if len(paths) > 1
    }

    print(f"\n{name} internal duplicates: {len(duplicates)}")

    for paths in duplicates.values():
        for path in paths:
            print(path)


# 4. Compare two datasets
def compare_datasets(name1, hashes1, name2, hashes2):

    common_hashes = set(hashes1.keys()) & set(hashes2.keys())

    print(f"\n{name1} vs {name2}: {len(common_hashes)} overlapping hashes")

    for image_hash in common_hashes:

        print("\nMatching image:")

        for path in hashes1[image_hash]:
            print("Dataset 1:", path)

        for path in hashes2[image_hash]:
            print("Dataset 2:", path)


# 5. Collect hashes
train_hashes = collect_hashes(TRAIN_PATH)
validation_hashes = collect_hashes(VALIDATION_PATH)
test_hashes = collect_hashes(TEST_PATH)


# 6. Check duplicates within each split
check_internal_duplicates("Training", train_hashes)
check_internal_duplicates("Validation", validation_hashes)
check_internal_duplicates("Testing", test_hashes)


# 7. Check overlap between splits
compare_datasets(
    "Training", train_hashes,
    "Validation", validation_hashes
)

compare_datasets(
    "Training", train_hashes,
    "Testing", test_hashes
)

compare_datasets(
    "Validation", validation_hashes,
    "Testing", test_hashes
)


print("\nData leakage check completed.")

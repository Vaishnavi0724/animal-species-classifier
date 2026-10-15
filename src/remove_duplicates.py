
import os

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_path = os.path.join(
    project_path, "dataset", "animals", "train"
)

# Only these eight reviewed files will be removed.
files_to_remove = [
    ("elephant", "elephant2732.png"),
    ("lion", "lion2674.png"),
    ("elephant", "elephant305.jpg"),
    ("horse", "horse69.jpg"),
    ("elephant", "elephant2262.jpg"),
    ("lion", "lion2503.jpg"),
    ("lion", "lion2167.jpg"),
    ("lion", "lion2373.jpg"),
]

print("Original dataset:", dataset_path)

# Verify every target exists before deleting anything.
missing_files = []

for animal, file_name in files_to_remove:
    file_path = os.path.join(dataset_path, animal, file_name)

    if not os.path.isfile(file_path):
        missing_files.append(file_path)

if missing_files:
    print("\nNo files were deleted.")
    print("These expected files were not found:")

    for path in missing_files:
        print(path)

else:
    print("\nFiles selected for removal:")

    for animal, file_name in files_to_remove:
        print(os.path.join(dataset_path, animal, file_name))

    confirmation = input(
        "\nType DELETE to permanently remove these 8 files: "
    )

    if confirmation == "DELETE":
        removed_count = 0

        for animal, file_name in files_to_remove:
            file_path = os.path.join(
                dataset_path, animal, file_name
            )

            os.remove(file_path)
            removed_count += 1

        print(f"\nRemoved files: {removed_count}")
        print("Duplicate cleanup completed.")

    else:
        print("\nCancelled. No files were deleted.")

import os

# Find the project folder
project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

split_path = os.path.join(
    project_path, "dataset", "split"
)

total_images = 0

# Check both datasets
for split_name in ("train", "test"):

    print(f"\n{split_name.upper()} DATASET")

    split_total = 0

    split_folder = os.path.join(
        split_path, split_name
    )

    for animal in sorted(os.listdir(split_folder)):

        animal_path = os.path.join(
            split_folder, animal
        )

        if not os.path.isdir(animal_path):
            continue

        image_count = sum(
            1
            for file_name in os.listdir(animal_path)
            if os.path.isfile(
                os.path.join(animal_path, file_name)
            )
            and file_name.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            )
        )

        print(f"{animal}: {image_count} images")

        split_total += image_count

    print("Split total:", split_total)
    total_images += split_total

print("\nTOTAL IMAGES:", total_images)
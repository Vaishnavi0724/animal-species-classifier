
import os

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

folders = {
    "Original": os.path.join(
        project_path, "dataset", "animals", "train"
    ),
    "Processed": os.path.join(
        project_path, "dataset", "processed"
    ),
}

classes = ["cat", "dog", "elephant", "horse", "lion"]

for folder_name, base_path in folders.items():
    print(f"\n======= {folder_name} DATASET =======")
    print("Path:", base_path)

    total = 0

    for animal in classes:
        animal_path = os.path.join(base_path, animal)

        if not os.path.isdir(animal_path):
            print(f"{animal}: folder missing")
            continue

        count = sum(
            1 for name in os.listdir(animal_path)
            if os.path.isfile(os.path.join(animal_path, name))
        )

        print(f"{animal}: {count}")
        total += count

    print("Total:", total)
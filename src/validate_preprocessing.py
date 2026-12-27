import os
from PIL import Image

#Locating project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Locating processed path
processed_path = os.path.join(
    project_path,
    "dataset",
    "processed"
)

expected_classes = [
    "cat", "dog", "elephant", "horse", "lion"
]

total_images = 0
total_failed = 0
total_wrong_size = 0
total_wrong_mode = 0

for animal in expected_classes:
    animal_path = os.path.join(processed_path,animal)

    if not os.path.isdir(animal_path):
        print(f"{animal} : Folder Missing!")
        continue

    image_count = 0
    failed_count = 0
    wrong_size_count = 0
    wrong_mode_count = 0

    for file_name in os.listdir(animal_path):
        file_path = os.path.join(animal_path, file_name)

        if not os.path.isfile(file_path):
            continue

        try:
            
            with Image.open(file_path) as img:
                img.load()
                image_count += 1

                if image_count <= 3:
                    print(
                    f"{animal} sample: {file_name} "
                    f"-> size={img.size}, mode={img.mode}"
                     )

                if img.size != (224, 224):
                    wrong_size_count += 1

                if img.mode != "RGB":
                    wrong_mode_count += 1

        except Exception as error:
            print("Unreadable: ",file_path,error)
            failed_count += 1

    total_images += image_count
    total_failed += failed_count
    total_wrong_size += wrong_size_count
    total_wrong_mode += wrong_mode_count

    print(f"\n{animal} : ")
    print("Images found : ", image_count)
    print("Unreadable : ", failed_count)
    print("Wrong Dimensions: ",wrong_size_count)
    print("Wrong Colour mode: ",wrong_mode_count)

#Final Report
print("______Final Report______")
print("Total images: ",total_images)
print("Unreadable images: ",total_failed)
print("Images with incorrect dimensions: ",total_wrong_size)
print("Images not in RGB mode: ",total_wrong_mode)
print("_____Completed_____")


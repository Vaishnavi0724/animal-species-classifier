import os
from PIL import Image

#Locating project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Locating dataset path
dataset_path = os.path.join(
    project_path,
    "dataset",
    "animals",
    "train"
)

print("Project path:", project_path)
print("Dataset path:", dataset_path)
print("Dataset exists:", os.path.exists(dataset_path))

#processed path
processed_path = os.path.join(
    project_path,
    "dataset",
    "processed"
)

os.makedirs(processed_path, exist_ok=True)

#Visiting each file
for animal in os.listdir(dataset_path):
    animal_path = os.path.join(dataset_path, animal)

    if not os.path.isdir(animal_path):
        continue

    #Creating output path
    output_animal_path = os.path.join(processed_path, animal)
    os.makedirs(output_animal_path, exist_ok=True)

    processed_count = 0
    failed_count = 0

    for file_name in os.listdir(animal_path):
        file_path = os.path.join(animal_path,file_name)

        if not os.path.isfile(file_path):
            continue

        try:

            #Checking if pillow can open the image or not
            with Image.open(file_path) as img:
                img.verify()

            with Image.open(file_path) as img:
                img = img.convert("RGB")
                img = img.resize((224, 224))
                output_file_path = os.path.join(
                    output_animal_path,
                    os.path.splitext(file_name)[0] + ".jpg"
                )

                img.save(output_file_path, "JPEG")
                processed_count += 1
        except Exception as error:
            print("Failed to process image: ",file_path, '|',error)
            failed_count += 1

    print(f"{animal} : {processed_count} processed")
    print(f"{failed_count} failed")

print("Preprocessing completed")

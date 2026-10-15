import os
from PIL import Image

#Finding project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Set input and output folders
validation_path = os.path.join(
    project_path,"dataset", "animals", "val"
)

processed_validation_path = os.path.join(
    project_path, "dataset", "processed_validation_224"
)

#Checking if original validation exists or not
if not os.path.isdir(validation_path):
    raise FileNotFoundError(
        f"Validation folder not found: {validation_path}"
    )

#Avoiding accident mixing of old and new files
#If this output folder already exists stop and inspect it first
if os.path.exists(processed_validation_path):
    raise FileExistsError(
        f"Output Folder already exists: {processed_validation_path}\n"
        "Inspect it before deciding whether to reuse or reset it"
    )

#Creating output folder
os.makedirs(processed_validation_path)

#Setting target image size
image_size = (224,224)

total_images = 0
failed_images = 0

#Processing each animal class
for animal in sorted(os.listdir(validation_path)):
    animal_path = os.path.join(validation_path,animal)

    #Skip anything that is not in animal folder
    if not os.path.isdir(animal_path):
        continue

    output_animal_path = os.path.join(
        processed_validation_path, animal
    )
    os.makedirs(output_animal_path)

    class_count = 0

    #Process each image  in this class
    for file_name in sorted(os.listdir(animal_path)):
        image_path = os.path.join(animal_path, file_name)

        if not os.path.isfile(image_path):
            continue

        try:
            #Open and fully load the file
            with Image.open(image_path) as image:
                image.load()
                image  = image.convert("RGB")
                image = image.resize(image_size)

                #Save using JPEG extension
                output_name = os.path.splitext(file_name)[0] +".jpg"
                output_path = os.path.join(
                    output_animal_path, output_name
                )
                image.save(output_path, "JPEG")

            total_images += 1
            class_count += 1

        except Exception as error:
            failed_images += 1
            print(f"Failed : {image_path} | {error}")

    print(f"{animal} : {class_count} images processed")

print("____Validation Process Completed____")
print("Total images processed : ", total_images)
print("Failed_iamges: ",failed_images)
print("Output folder: ", processed_validation_path)

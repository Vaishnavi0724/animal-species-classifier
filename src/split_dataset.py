import os
import random
import shutil

#Finding project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Define input and ouput paths
processed_path = os.path.join(
    project_path, "dataset", "processed" 
)

split_path = os.path.join(
    project_path, "dataset", "split"
)

#Check input folder
if not os.path.isdir(processed_path):
    raise FileNotFoundError(
        f"Processed dataset not found: {processed_path}"
    )

#Avoid new ouput files with old ones
if os.path.exists(split_path):
    raise FileExistsError(
        f"Split folder already exists: {split_path}\n"
        "Inspect it before running the split again."
    )

#find animal class folders
animals = sorted(
     name
    for name in os.listdir(processed_path)
    if os.path.isdir(os.path.join(processed_path,name))
)

if not animals:
    raise ValueError("No animal class folders were found.")

#set split settings
train_ratio = 0.85
random_generator = random.Random(42)

allowed_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Create the train and test folders
for split_name in ("train", "test"):
    for animal in animals:
        animal_output_path = os.path.join(
            split_path, split_name, animal
        )
        os.makedirs(animal_output_path, exist_ok=True)


#Split each animal class separately
total_train = 0
total_test = 0

for animal in animals:

    animal_path = os.path.join(processed_path, animal)

    image_files = sorted(
        file_name
        for file_name in os.listdir(animal_path)
        if os.path.isfile(os.path.join(animal_path, file_name))
        and file_name.lower().endswith(allowed_extensions)
    )

    if len(image_files) < 2:
        raise ValueError(
            f"Not enough images to split for class: {animal}"
        )

    #Shuffle the filenames reproducibly
    random_generator.shuffle(image_files)

    #Calculate the number of training images
    train_count = int(len(image_files) * train_ratio)

    train_files = image_files[:train_count]
    test_files = image_files[train_count:]

    #Copy training images
    for file_name in train_files:
        source = os.path.join(animal_path, file_name)
        destination = os.path.join(
            split_path , "train", animal, file_name
        )
        print("SOURCE:", source)
        print("SOURCE EXISTS:", os.path.isfile(source))
        print("DESTINATION:", destination)
        print("DESTINATION FOLDER EXISTS:",
        os.path.isdir(os.path.dirname(destination)))
        shutil.copy2(source,destination)

    #Copy testing images
    for file_name in test_files:
        source = os.path.join(animal_path,file_name)
        destination = os.path.join(
            split_path, "test", animal, file_name
        )
        shutil.copy2(source,destination)

    total_train += len(train_files)
    total_test += len(test_files)

    print(
        f"{animal}: "
        f"Train: {len(train_files)}"
        f"Test : {len(test_files)}"
    )

print("_____Datset splitting completed_____")
print("Total training images: ", total_train)
print("Total testing images: ",total_test)
print("Output Folder: ",split_path)
        



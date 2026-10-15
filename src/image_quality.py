import os
import cv2
import numpy as np
from PIL import Image

#locating the project folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#locating dataset path
dataset_path = os.path.join(
    project_path,
    "dataset",
    "animals",
    "train"
)

#Where images should be looking
print("Project path:", project_path)
print("Dataset path:", dataset_path)
print("Dataset exists:", os.path.exists(dataset_path))
if not os.path.isdir(dataset_path):
    raise FileNotFoundError(
        f"Dataset folder not found: {dataset_path}"
    )


#Counters
image_count = 0
corrupted_images = []
possibly_blurry_images = []
possibly_blank_images = []
small_images = []

#Visiting each file
for animal in os.listdir(dataset_path):
    animal_path = os.path.join(dataset_path, animal)

    if not os.path.isdir(animal_path):
        continue

    for file_name in os.listdir(animal_path):
        file_path = os.path.join(animal_path, file_name)

        if not os.path.isfile(file_path):
            continue

        image_count += 1

        try:
            #Checking if pillow can open the image or not
            with Image.open(file_path) as img:
                img.verify()

            #Inspecting image pixels
            with Image.open(file_path) as img:
                img = img.convert("RGB")
                width,height = img.size

                if width < 100 or height < 100:
                    small_images.append(file_path)

                #Convert to numpy array
                img_array = np.array(img)

                #Identifying Blank images
                if np.std(img_array) < 5:
                    possibly_blank_images.append(file_path)

            #Read the image with openCV
            image = cv2.imread(file_path)

            if image is None:
                corrupted_images.append(file_path)
                continue

            #Measure the edge with laplacian variance
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blur_score = cv2.Laplacian(gray,cv2.CV_64F).var()

            #Identifying blurry images
            if blur_score < 50:
                possibly_blurry_images.append((file_path, round(blur_score,2)))

        except Exception as error:
            corrupted_images.append(file_path)
            print("Could not inspect: ",file_path, "|",error)

#Displaying the report
print("___________Image Quality Report___________")
print("Total images : ", image_count)
print("Possibly Blank Images: ",len(possibly_blank_images))
print("Possibly Blurry Images: ", len(possibly_blurry_images))
print("Small Images: ",len(small_images))
print("Corrupted/Unreadable Images: ",len(corrupted_images))
print("______Quality Image report completed.No Images were removed from dataset.______")
                

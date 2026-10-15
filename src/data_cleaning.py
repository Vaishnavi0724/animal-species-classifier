import os
import hashlib
from collections import Counter
from PIL import Image

#Finding project Folder
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Finding dataset Folder
dataset_path = os.path.join(
    project_path,
    "dataset",
    "animals",
    "train"
)

#Duplicate images detection
seen_hashes = { }
duplicate_count = 0

for animal in os.listdir(dataset_path):

    #Get the path of animal folder
    animal_path = os.path.join(dataset_path,animal)

    if not os.path.isdir(os.path.join(dataset_path, animal)):
        continue
    for file in os.listdir(animal_path):
        
        #Get the path of file_path
        file_path = os.path.join(animal_path, file)

        if not os.path.isfile(file_path):
            continue
        try:
            with open(file_path, "rb") as image_file:
                 file_hash = hashlib.sha256(
                    image_file.read()
                 ).hexdigest()

            if file_hash in seen_hashes:
                print("Duplicate found: ",file_path)
                print("Duplicate found: ",seen_hashes[file_hash])
                duplicate_count += 1
            else:
                seen_hashes[file_hash] = file_path
        except OSError as error:
            print("Could not open file: ",file_path, error)

#Store Counts of image properties
dimensions_count = Counter()
format_counts = Counter()
mode_counts = Counter()

total_images = 0
failed_images = 0

#Inspecting each animal's images
for animals in os.listdir(dataset_path):
    animal_path = os.path.join(dataset_path,animals)
    if not os.path.isdir(animal_path):
        continue
    for file in os.listdir(animal_path):
        file_path = os.path.join(animal_path, file)
        try:
            with Image.open(file_path) as image:
                dimensions_count[image.size] += 1
                format_counts[image.format] += 1
                mode_counts[image.mode] += 1
                total_images += 1
        except Exception as error:
            failed_images += 1
            print("could not inspect: ", file_path,error)
# results of image inspection report
print("_________Image insepction report_________")
print("Total images inspected: ",total_images)
print("Toatl images failed to inspect: ", failed_images)
print("Image dimensions count: ",dimensions_count.most_common(10))
print("Image format count: ",format_counts)
print("Image mode count: ",mode_counts)
print("Total duplicate images found: ", duplicate_count)
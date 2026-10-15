import os
import hashlib
from collections import defaultdict

 #Locating project_path
project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#Locating dataset_path
dataset_path = os.path.join(
    project_path,
    "dataset",
    "animals",
    "train"
)

print("Dataset_path : ",dataset_path)
print("Dataset exists: ",os.path.isdir(dataset_path))

#Create a dictionary to group identical files
hash_groups = defaultdict(list)

#Visit every animal and class
for animal in os.listdir(dataset_path):
    animal_path = os.path.join(dataset_path,animal)

    if not os.path.isdir(animal_path):
        continue

    for file_name in os.listdir(animal_path):
        file_path = os.path.join(animal_path, file_name)

        if not os.path.isfile(file_path):
            continue

        try:
            sha256 = hashlib.sha256()

            with open(file_path, "rb") as image_file:
                for chunk in iter(
                    lambda : image_file.read(1024 *1024),
                    b""
                ):
                    sha256.update(chunk)

            file_hash = sha256.hexdigest()
            hash_groups[file_hash].append(
                (animal, file_path)
            )
        except OSError as error:
            print("could not read", file_path,error)

#Find and display duplicate groups
duplicate_groups = 0
extra_copies = 0

print("\n__________DUPLICATE REVIEW REPORT_________")

for file_hash, files in hash_groups.items():
    if len(files) > 1:
        duplicate_groups += 1
        extra_copies += len(files) - 1

        print(f"Duplicate group {duplicate_groups}")

        for animal, file_path in files:
            print(f"Class: {animal} | File: {file_path}")

        classes = {animal for animal, _ in files}
        if len(classes) > 1:
            print(
                "  WARNING: Identical files have "
                "different animal labels!"
            )

#Summary
print("_____Summary_____")
print("Dupliacte groups : ",duplicate_groups)
print("Extra dupliacte copies: ",extra_copies)
print("No images were deleted")


import os
import random
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageEnhance, ImageFilter

# 1. Find the project folder
project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# 2. Find the cat training folder
cat_folder = os.path.join(
    project_path, "dataset", "split", "train", "cat"
)

# 3. Get image filenames
image_files = [
    file for file in os.listdir(cat_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

if not image_files:
    raise ValueError("No images found in the cat training folder.")

# 4. Select and open one image
image_name = random.choice(image_files)
image_path = os.path.join(cat_folder, image_name)

original = Image.open(image_path).convert("RGB")

# 5. Apply three types of augmentation
flipped = ImageOps.mirror(original)

rotated = original.rotate(
    10,
    resample=Image.Resampling.BICUBIC,
    expand=False
)

bright = ImageEnhance.Brightness(original).enhance(1.3)
dark = ImageEnhance.Brightness(original).enhance(0.7)

blurred = original.filter(
    ImageFilter.GaussianBlur(radius = 2)
)
print("Original size:", original.size)
print("Blurred size:", blurred.size)

blurred.show()

# 6. Store all five images
images = [original, flipped, rotated, bright, dark]

titles = [
    "Original",
    "Horizontal Flip",
    "Rotation: 10 degrees",
    "Brighter",
    "Darker",
    "Gaussian Blur"
]

# 7. Display all five images
fig, axes = plt.subplots(1, 6, figsize=(21, 5))

for ax, image, title in zip(axes, images, titles):
    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()

# 8. Verify image properties
print("\nImage verification:")

for title, image in zip(titles, images):
    print(
        title,
        "| Size:", image.size,
        "| Mode:", image.mode
    )

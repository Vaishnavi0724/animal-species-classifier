import os
import torch
import numpy as np

from PIL import Image

from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights
)

from config import (
    VALIDATION_PATH,
    TARGET_CLASS,
    MASK_PATH,
    DETECTION_THRESHOLD,
    MASK_THRESHOLD
)

# 2. DEVICE SELECTION

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)


# 3. LOAD PRETRAINED SEGMENTATION MODEL

weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT

model = maskrcnn_resnet50_fpn(weights=weights)

model = model.to(device)

model.eval()

transform = weights.transforms()

categories = weights.meta["categories"]

elephant_index = categories.index(TARGET_CLASS)

print("Model loaded successfully")
print("Elephant class index:", elephant_index)

# 4. LOAD ELEPHANT IMAGES

elephant_folder = os.path.join(
    VALIDATION_PATH, TARGET_CLASS
)

image_files = sorted([
    filename for filename in os.listdir(elephant_folder)
    if filename.lower().endswith((".jpg", ".jpeg", ".png"))
])

print("Total images:", len(image_files))

os.makedirs(MASK_PATH, exist_ok=True)

# 5. INITIALIZE COUNTERS
successful = 0
failed = 0

failed_images = []

# 6. IMAGE SEGMENTATION

with torch.no_grad():

    for filename in image_files:

        image_path = os.path.join(
            elephant_folder, filename
        )

        # Open image and convert to RGB

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Apply transformations

        image_tensor = transform(image).to(device)

        # Perform segmentation

        prediction = model([image_tensor])[0]

        # Extract predictions

        labels = prediction["labels"]

        scores = prediction["scores"]

        masks = prediction["masks"]

        # 7. DISPLAY DETECTION SCORES

        print("\nImage:", filename)

        if len(labels) == 0:
            print("No objects detected.")

        for label, score in zip(labels, scores):

            animal = categories[label.item()]

            confidence = score.item() * 100

            print(animal, round(confidence, 2), "%")

        # 8. SELECT ELEPHANT DETECTIONS

        selected = (
            (labels == elephant_index) &
            (scores >= DETECTION_THRESHOLD)
        )

        if not selected.any():

            failed += 1

            failed_images.append(filename)

            print("No elephant passed the threshold.")

            continue

        # 9. GENERATE BINARY MASK
        
        binary_mask = (
            masks[selected, 0] >= MASK_THRESHOLD
        ).any(dim=0)

        if not binary_mask.any():

            failed += 1

            failed_images.append(filename)

            print("Empty mask generated.")

            continue

        mask_array = binary_mask.cpu().numpy()

        mask_array = mask_array.astype(np.uint8) * 255

        # 10. SAVE BINARY MASK

        mask_image = Image.fromarray(mask_array)

        mask_name = filename + ".png"

        mask_path = os.path.join(
            MASK_PATH, mask_name
        )

        mask_image.save(mask_path)

        successful += 1

        print("Mask saved:", mask_name)

# 11. DISPLAY SEGMENTATION RESULTS

total_processed = successful + failed

print("\n===== SEGMENTATION RESULTS =====")

print("Total processed:", total_processed)

print("Successful:", successful)

print("Failed:", failed)

if total_processed > 0:

    success_rate = (successful / total_processed) * 100

    failure_rate = (failed / total_processed) * 100

    print("Success rate:", round(success_rate, 2), "%")

    print("Failure rate:", round(failure_rate, 2), "%")

# 12. DISPLAY FAILED IMAGES

print("\n===== FAILED IMAGES =====")

for filename in failed_images:
    print(filename)
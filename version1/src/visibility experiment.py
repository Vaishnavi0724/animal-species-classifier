# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================

import os
import torch
import numpy as np
import pandas as pd

from PIL import Image
from torchvision import transforms
from model import AnimalCNN

from config import (
    VALIDATION_PATH,
    BEST_MODEL_PATH,
    TARGET_CLASS,
    CONFUSED_CLASS,
    CLASSES,
    IMAGE_SIZE,
    MASK_PATH,
    VISIBILITY_PATH,
    VISIBILITY_CSV,
    OCCLUSION_LEVELS,
    OCCLUSION_POSITIONS,
    OCCLUSION_COLOR,
    BASELINE_CSV
)


# ==================================================
# 2. DEVICE SELECTION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==================================================
# 3. LOAD TRAINED CNN
# ==================================================

model = AnimalCNN().to(device)

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully")


# ==================================================
# 4. IMAGE PREPROCESSING
# ==================================================

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor()
])


# ==================================================
# 5. LOAD BASELINE IMAGES
# ==================================================

elephant_folder = os.path.join(
    VALIDATION_PATH, TARGET_CLASS
)

baseline = pd.read_csv(BASELINE_CSV)

image_files = baseline["Image Name"].tolist()

print("Total images:", len(image_files))

if baseline["Image Name"].duplicated().any():
    raise ValueError("Duplicate baseline filenames found.")


# ==================================================
# 6. MODEL PREDICTION FUNCTION
# ==================================================

@torch.no_grad()
def predict(image):

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0).to(device)

    outputs = model(image_tensor)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(
        probabilities, dim=1
    )

    predicted_class = CLASSES[predicted_index.item()]

    return {

        "Predicted Class": predicted_class,

        "Confidence": confidence.item() * 100,

        "Elephant Probability":
            probabilities[0][CLASSES.index(TARGET_CLASS)].item() * 100,

        "Lion Probability":
            probabilities[0][CLASSES.index(CONFUSED_CLASS)].item() * 100
    }


# ==================================================
# 7. OCCLUSION FUNCTION
# ==================================================

def apply_occlusion(image_array, mask, level, position):

    modified_image = image_array.copy()

    # Retrieve elephant pixel coordinates

    y, x = np.where(mask)

    total_pixels = len(y)

    # Calculate number of pixels to hide

    hidden_pixels = round(
        total_pixels * level / 100
    )

    # Select occlusion direction

    if position.lower() == "top":

        indices = np.argsort(y, kind="stable")

    elif position.lower() == "bottom":

        indices = np.argsort(-y, kind="stable")

    elif position.lower() == "left":

        indices = np.argsort(x, kind="stable")

    elif position.lower() == "right":

        indices = np.argsort(-x, kind="stable")

    else:

        raise ValueError("Invalid occlusion position.")

    # Select required elephant pixels

    selected = indices[:hidden_pixels]

    # Hide selected pixels

    modified_image[
        y[selected], x[selected]
    ] = OCCLUSION_COLOR

    return modified_image, hidden_pixels


# ==================================================
# 8. INITIALIZE RESULT STORAGE
# ==================================================

results = []

processed = 0

skipped = 0

skipped_images = []


# ==================================================
# 9. LOAD IMAGES AND SEGMENTATION MASKS
# ==================================================

for filename in image_files:

    image_path = os.path.join(
        elephant_folder, filename
    )

    mask_path = os.path.join(
        MASK_PATH, filename + ".png"
    )

    # Check whether mask exists

    if not os.path.isfile(mask_path):

        skipped += 1

        skipped_images.append(filename)

        continue

    # Load original image

    with Image.open(image_path) as img:

        image = img.convert("RGB")

    image_array = np.array(image)

    # Load binary mask

    with Image.open(mask_path) as img:

        mask = np.array(img.convert("L")) > 127

    # Verify mask dimensions and contents

    if (
        mask.shape != image_array.shape[:2]
        or not mask.any()
        or mask.all()
    ):

        skipped += 1

        skipped_images.append(filename)

        continue

    processed += 1

    print("Processing:", filename)

    total_elephant_pixels = int(
        np.count_nonzero(mask)
    )


    # ==============================================
    # 10. ORIGINAL IMAGE - 0% OCCLUSION
    # ==============================================

    original_prediction = predict(image)

    original_class = original_prediction[
        "Predicted Class"
    ]

    results.append({

        "Image Name": filename,

        "Occlusion Level": 0,

        "Visibility Percentage": 100,

        "Position": "Original",

        "Total Elephant Pixels":
            total_elephant_pixels,

        "Hidden Pixels": 0,

        "Actual Class": TARGET_CLASS,

        "Predicted Class": original_class,

        "Confidence":
            original_prediction["Confidence"],

        "Elephant Probability":
            original_prediction["Elephant Probability"],

        "Lion Probability":
            original_prediction["Lion Probability"],

        "Correct Prediction":
            original_class == TARGET_CLASS,

        "Elephant to Lion":
            original_class == CONFUSED_CLASS
    })


    # ==============================================
    # 11. APPLY PARTIAL VISIBILITY
    # ==============================================

    for level in OCCLUSION_LEVELS:

        if level == 0:
            continue

        for position in OCCLUSION_POSITIONS:

            modified_array, hidden_pixels = apply_occlusion(
                image_array,
                mask,
                level,
                position
            )

            modified_image = Image.fromarray(
                modified_array
            )


            # ======================================
            # 12. MODEL INFERENCE
            # ======================================

            prediction = predict(modified_image)

            predicted_class = prediction[
                "Predicted Class"
            ]

            visibility_percentage = (
                1 - hidden_pixels / total_elephant_pixels
            ) * 100


            # ======================================
            # 13. STORE PREDICTION RESULTS
            # ======================================

            results.append({

                "Image Name": filename,

                "Occlusion Level": level,

                "Visibility Percentage":
                    visibility_percentage,

                "Position": position,

                "Total Elephant Pixels":
                    total_elephant_pixels,

                "Hidden Pixels": hidden_pixels,

                "Actual Class": TARGET_CLASS,

                "Predicted Class": predicted_class,

                "Confidence":
                    prediction["Confidence"],

                "Elephant Probability":
                    prediction["Elephant Probability"],

                "Lion Probability":
                    prediction["Lion Probability"],

                "Correct Prediction":
                    predicted_class == TARGET_CLASS,

                "Elephant to Lion":
                    predicted_class == CONFUSED_CLASS
            })


            # ======================================
            # 14. SAVE MODIFIED IMAGES
            # ======================================

            condition_folder = os.path.join(
                VISIBILITY_PATH,
                f"occlusion_{level}",
                position
            )

            os.makedirs(
                condition_folder,
                exist_ok=True
            )

            modified_image.save(
                os.path.join(
                    condition_folder,
                    filename + ".png"
                )
            )


# ==================================================
# 15. VERIFY BASELINE PREDICTIONS
# ==================================================

if not results:

    raise ValueError(
        "No usable segmentation masks found."
    )

df = pd.DataFrame(results)

original = df[
    df["Occlusion Level"] == 0
]

verification = original.merge(
    baseline,
    on="Image Name",
    suffixes=("_new", "_baseline"),
    validate="one_to_one"
)

if not (
    verification["Predicted Class_new"]
    == verification["Predicted Class_baseline"]
).all():

    raise ValueError(
        "Original predictions differ from baseline."
    )

print("Baseline predictions verified successfully.")


# ==================================================
# 16. SAVE EXPERIMENTAL RESULTS
# ==================================================

df.to_csv(
    VISIBILITY_CSV,
    index=False
)

print("Visibility results saved successfully.")


# ==================================================
# 17. CONDITION-WISE ANALYSIS
# ==================================================

summary = []

for (level, position), group in df.groupby(
    ["Occlusion Level", "Position"]
):

    total = len(group)

    correct = group["Correct Prediction"].sum()

    incorrect = total - correct

    elephant_to_lion = group[
        "Elephant to Lion"
    ].sum()

    recall = (correct / total) * 100

    error_rate = (incorrect / total) * 100

    lion_rate = (elephant_to_lion / total) * 100

    mean_confidence = group["Confidence"].mean()

    mean_elephant_probability = (
        group["Elephant Probability"].mean()
    )

    mean_lion_probability = (
        group["Lion Probability"].mean()
    )

    summary.append({

        "Occlusion Level": level,

        "Position": position,

        "Total Images": total,

        "Correct Predictions": correct,

        "Incorrect Predictions": incorrect,

        "Elephant Recall": recall,

        "Error Rate": error_rate,

        "Elephant to Lion": elephant_to_lion,

        "Elephant to Lion Rate": lion_rate,

        "Mean Confidence": mean_confidence,

        "Mean Elephant Probability":
            mean_elephant_probability,

        "Mean Lion Probability":
            mean_lion_probability
    })


# ==================================================
# 18. SAVE CONDITION-WISE SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    os.path.dirname(VISIBILITY_CSV),
    "visibility_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# ==================================================
# 19. OCCLUSION LEVEL-WISE ANALYSIS
# ==================================================

level_summary = df.groupby(
    "Occlusion Level"
).agg({

    "Correct Prediction": "mean",

    "Elephant to Lion": "mean",

    "Confidence": "mean",

    "Elephant Probability": "mean",

    "Lion Probability": "mean"

}).reset_index()

level_summary["Correct Prediction"]


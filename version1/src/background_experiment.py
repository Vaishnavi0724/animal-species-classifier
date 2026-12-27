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
    BACKGROUND_PATH,
    BACKGROUND_COLOR,
    BACKGROUND_CSV,
    REPLACEMENT_BACKGROUND_PATH,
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
# 5. LOAD ORIGINAL IMAGES AND MASKS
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
# 6. LOAD REPLACEMENT BACKGROUNDS
# ==================================================

backgrounds = {}

for filename in sorted(
    os.listdir(REPLACEMENT_BACKGROUND_PATH)
):

    if filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    ):

        path = os.path.join(
            REPLACEMENT_BACKGROUND_PATH,
            filename
        )

        with Image.open(path) as img:

            background = img.convert("RGB")

            background = background.resize(IMAGE_SIZE)

            backgrounds[filename] = np.array(background)

print("Backgrounds loaded:", len(backgrounds))

if not backgrounds:
    print("Warning: Background replacement will be skipped.")


# ==================================================
# 7. MODEL PREDICTION FUNCTION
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
# 8. INITIALIZE RESULT STORAGE
# ==================================================

results = []

processed = 0

skipped = 0

skipped_images = []


# ==================================================
# 9. BACKGROUND EXPERIMENT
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

    # Verify mask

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

    conditions = {}


    # ==============================================
    # CONDITION 1 - ORIGINAL IMAGE
    # ==============================================

    conditions["Original"] = image_array.copy()


    # ==============================================
    # CONDITION 2 - BACKGROUND REMOVED
    # ==============================================

    removed = image_array.copy()

    removed[~mask] = BACKGROUND_COLOR

    conditions["Background Removed"] = removed


    # ==============================================
    # CONDITION 3 - BACKGROUND REPLACED
    # ==============================================

    for name, background in backgrounds.items():

        replaced = image_array.copy()

        replaced[~mask] = background[~mask]

        conditions["Replaced_" + name] = replaced


    # ==============================================
    # CONDITION 4 - BACKGROUND ONLY
    # ==============================================

    background_only = image_array.copy()

    background_only[mask] = BACKGROUND_COLOR

    conditions["Background Only"] = background_only


    # ==============================================
    # 10. PREDICT EACH EXPERIMENTAL CONDITION
    # ==============================================

    for condition, modified_array in conditions.items():

        modified_image = Image.fromarray(
            modified_array
        )

        prediction = predict(modified_image)

        predicted_class = prediction["Predicted Class"]

        # Save individual predictions

        results.append({

            "Image Name": filename,

            "Condition": condition,

            "Actual Class": (
                TARGET_CLASS
                if condition != "Background Only"
                else "No visible elephant"
            ),

            "Predicted Class": predicted_class,

            "Confidence": prediction["Confidence"],

            "Elephant Probability":
                prediction["Elephant Probability"],

            "Lion Probability":
                prediction["Lion Probability"],

            "Correct Prediction": (
                predicted_class == TARGET_CLASS
                if condition != "Background Only"
                else None
            ),

            "Lion Prediction":
                predicted_class == CONFUSED_CLASS
        })


        # ==========================================
        # 11. SAVE MODIFIED IMAGES
        # ==========================================

        condition_folder = os.path.join(
            BACKGROUND_PATH, condition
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
# 12. SAVE EXPERIMENT RESULTS
# ==================================================

if not results:
    raise ValueError("No usable segmentation masks found.")

df = pd.DataFrame(results)

# Verify original predictions against baseline

original = df[df["Condition"] == "Original"]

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

    raise ValueError("Original predictions differ from baseline.")

df.to_csv(BACKGROUND_CSV, index=False)

print("\nBackground results saved successfully.")


# ==================================================
# 13. CALCULATE EXPERIMENTAL METRICS
# ==================================================

summary = []

for condition, group in df.groupby(
    "Condition", sort=False
):

    total = len(group)

    lion_count = (
        group["Predicted Class"] == CONFUSED_CLASS
    ).sum()

    lion_rate = (lion_count / total) * 100

    mean_confidence = group["Confidence"].mean()

    mean_elephant_probability = (
        group["Elephant Probability"].mean()
    )

    mean_lion_probability = (
        group["Lion Probability"].mean()
    )

    if condition != "Background Only":

        correct = (
            group["Predicted Class"] == TARGET_CLASS
        ).sum()

        recall = (correct / total) * 100

        incorrect = total - correct

    else:

        correct = np.nan
        incorrect = np.nan
        recall = np.nan

    summary.append({

        "Condition": condition,

        "Total Images": total,

        "Correct Predictions": correct,

        "Incorrect Predictions": incorrect,

        "Elephant Recall": recall,

        "Lion Predictions": lion_count,

        "Lion Prediction Rate": lion_rate,

        "Mean Confidence": mean_confidence,

        "Mean Elephant Probability":
            mean_elephant_probability,

        "Mean Lion Probability":
            mean_lion_probability
    })


# ==================================================
# 14. SAVE SUMMARY
# ==================================================

summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    os.path.dirname(BACKGROUND_CSV),
    "background_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

skipped_path = os.path.join(
    os.path.dirname(BACKGROUND_CSV),
    "background_skipped.csv"
)

pd.DataFrame({
    "Image Name": skipped_images
}).to_csv(skipped_path, index=False)


# ==================================================
# 15. DISPLAY FINAL RESULTS
# ==================================================

print("\n===== BACKGROUND EXPERIMENT RESULTS =====")

print("Total available images:", len(image_files))

print("Successfully processed:", processed)

print("Skipped images:", skipped)

print("Replacement backgrounds:", len(backgrounds))

print("\n===== CONDITION-WISE ANALYSIS =====")

print(summary_df.round(2).to_string(index=False))

print("\nResults saved at:", BACKGROUND_CSV)

print("Summary saved at:", summary_path)

print("\n===== BACKGROUND EXPERIMENT COMPLETED =====")
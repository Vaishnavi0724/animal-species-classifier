
# 1. IMPORT LIBRARIES AND CONFIGURATIONS

import os
import torch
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
    BASELINE_CSV
)



# 2. DEVICE SELECTION

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)



# 3. LOAD TRAINED CNN

model = AnimalCNN().to(device)

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.eval()

print("Model loaded successfully")



# 4. IMAGE PREPROCESSING


transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor()
])



# 5. LOAD ELEPHANT VALIDATION IMAGE FILENAMES


elephant_folder = os.path.join(
    VALIDATION_PATH, TARGET_CLASS
)

image_files = sorted([
    filename for filename in os.listdir(elephant_folder)
    if filename.lower().endswith((".jpg", ".jpeg", ".png"))
    and os.path.isfile(os.path.join(elephant_folder, filename))
])

print("Total elephant images:", len(image_files))
print("First five images:", image_files[:5])

if len(image_files) == 0:
    raise ValueError("No elephant images found.")

if len(image_files) != 299:
    raise ValueError(
        f"Expected 299 images, found {len(image_files)}."
    )


# 6. INITIALIZE RESULT STORAGE AND COUNTERS


results = []

total_images = 0
correct_predictions = 0
incorrect_predictions = 0
elephant_to_lion = 0

prediction_frequency = {
    animal: 0 for animal in CLASSES
}



# 7. IMAGE LOADING AND MODEL INFERENCE


with torch.no_grad():

    for filename in image_files:

        # 7.1 Construct individual image path

        image_path = os.path.join(
            elephant_folder, filename
        )

        # 7.2 Open image and convert to RGB

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # 7.3 Apply image transformations

        image_tensor = transform(image)

        # 7.4 Add batch dimension

        image_tensor = image_tensor.unsqueeze(0)

        # 7.5 Move tensor to device

        image_tensor = image_tensor.to(device)

        # 7.6 Forward propagation

        outputs = model(image_tensor)

        # 7.7 Apply Softmax

        probabilities = torch.softmax(outputs, dim=1)

        # 7.8 Extract prediction and confidence

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

        predicted_class = CLASSES[predicted_index.item()]

        confidence = confidence.item() * 100

        # 7.9 Update prediction counters

        total_images += 1

        prediction_frequency[predicted_class] += 1

        if predicted_class == TARGET_CLASS:
            correct_predictions += 1

        else:
            incorrect_predictions += 1

            if predicted_class == CONFUSED_CLASS:
                elephant_to_lion += 1

        # 7.10 Store individual prediction results

        results.append({

            "Image Name": filename,

            "Actual Class": TARGET_CLASS,

            "Predicted Class": predicted_class,

            "Confidence": confidence,

            "Cat Probability":
                probabilities[0][0].item() * 100,

            "Dog Probability":
                probabilities[0][1].item() * 100,

            "Elephant Probability":
                probabilities[0][2].item() * 100,

            "Horse Probability":
                probabilities[0][3].item() * 100,

            "Lion Probability":
                probabilities[0][4].item() * 100,

            "Correct Prediction":
                predicted_class == TARGET_CLASS,

            "Elephant to Lion":
                predicted_class == CONFUSED_CLASS
        })



# 8. CALCULATE BASELINE METRICS


# 8.1 Convert results into DataFrame

df = pd.DataFrame(results)


# 8.2 Calculate elephant recall

elephant_recall = (
    correct_predictions / total_images
) * 100


# 8.3 Calculate error rate

error_rate = (
    incorrect_predictions / total_images
) * 100


# 8.4 Calculate elephant-to-lion misclassification rate

elephant_to_lion_rate = (
    elephant_to_lion / total_images
) * 100


# 8.5 Calculate percentage of errors attributed to lion

if incorrect_predictions > 0:

    lion_error_share = (
        elephant_to_lion / incorrect_predictions
    ) * 100

else:
    lion_error_share = float("nan")


# 8.6 Calculate mean confidence and probabilities

mean_confidence = df["Confidence"].mean()

mean_elephant_probability = df[
    "Elephant Probability"
].mean()

mean_lion_probability = df[
    "Lion Probability"
].mean()


# 8.7 Calculate correct and incorrect prediction confidence

correct_mean_confidence = df.loc[
    df["Correct Prediction"], "Confidence"
].mean()

incorrect_mean_confidence = df.loc[
    ~df["Correct Prediction"], "Confidence"
].mean()


# 8.8 Display baseline results

print("\n===== BASELINE RESULTS =====")

print("Total images:", total_images)

print("Total stored predictions:", len(results))

print("Correct predictions:", correct_predictions)

print("Incorrect predictions:", incorrect_predictions)

print("Elephant to Lion:", elephant_to_lion)


# 8.9 Display baseline metrics

print("\n===== BASELINE METRICS =====")

print(
    "Elephant Recall:",
    round(elephant_recall, 2), "%"
)

print(
    "Error Rate:",
    round(error_rate, 2), "%"
)

print(
    "Elephant to Lion Rate:",
    round(elephant_to_lion_rate, 2), "%"
)

print(
    "Lion Share of Elephant Errors:",
    round(lion_error_share, 2), "%"
)

print(
    "Mean Confidence:",
    round(mean_confidence, 2), "%"
)

print(
    "Mean Elephant Probability:",
    round(mean_elephant_probability, 2), "%"
)

print(
    "Mean Lion Probability:",
    round(mean_lion_probability, 2), "%"
)

print(
    "Correct Prediction Mean Confidence:",
    round(correct_mean_confidence, 2), "%"
)

print(
    "Incorrect Prediction Mean Confidence:",
    round(incorrect_mean_confidence, 2), "%"
)


# 8.10 Display class-wise prediction frequency

print("\n===== PREDICTION FREQUENCY =====")

for animal, count in prediction_frequency.items():

    percentage = (count / total_images) * 100

    print(
        animal,
        ":",
        count,
        "(",
        round(percentage, 2),
        "%)"
    )



# 9. VERIFY AND SAVE BASELINE RESULTS


# 9.1 Verify stored prediction count

if total_images != len(results):
    raise ValueError(
        "Stored prediction count mismatch."
    )


# 9.2 Verify counter consistency

if correct_predictions + incorrect_predictions != total_images:
    raise ValueError(
        "Prediction counter mismatch."
    )


# 9.3 Verify prediction frequency

if sum(prediction_frequency.values()) != total_images:
    raise ValueError(
        "Prediction frequency mismatch."
    )


# 9.4 Verify elephant-to-lion count

if elephant_to_lion != prediction_frequency[CONFUSED_CLASS]:
    raise ValueError(
        "Elephant-to-lion count mismatch."
    )


# 9.5 Verify duplicate image records

if df["Image Name"].duplicated().any():
    raise ValueError(
        "Duplicate image records detected."
    )


# 9.6 Verify probability totals

probability_columns = [
    "Cat Probability",
    "Dog Probability",
    "Elephant Probability",
    "Horse Probability",
    "Lion Probability"
]

probability_sum = df[probability_columns].sum(axis=1)

if not probability_sum.between(99.99, 100.01).all():
    raise ValueError(
        "Class probabilities do not sum to 100%."
    )


# 9.7 Compare with previous evaluation

print("\n===== BASELINE VERIFICATION =====")

if (
    total_images == 299
    and correct_predictions == 150
    and incorrect_predictions == 149
):

    print("Previous prediction counts reproduced successfully.")

else:

    print("WARNING: Previous prediction counts do not match.")
    print("Verify model checkpoint and preprocessing.")


# 9.8 Save results into CSV

os.makedirs(
    os.path.dirname(BASELINE_CSV),
    exist_ok=True
)

df.to_csv(
    BASELINE_CSV,
    index=False
)

print("\n===== CSV VERIFICATION =====")

print("Baseline CSV saved successfully.")

print("Saved location:", BASELINE_CSV)

print("Total rows:", len(df))

print("Total columns:", len(df.columns))

print("\n===== BASELINE EXECUTION COMPLETED =====")
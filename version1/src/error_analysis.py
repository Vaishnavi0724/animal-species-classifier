import os
import torch
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from collections import Counter
from torch.utils.data import DataLoader

from model import AnimalCNN
from dataset_loader import AnimalDataset, transform

from config import(
    VALIDATION_PATH,
    MODEL_PATH,
    RESULTS_PATH,
    CLASSES,
    BATCH_SIZE
)

#2. Device Configuation
def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else"cpu"
    )

    print("Device: ", device)

    #3. Load the trained CNN
    model = AnimalCNN().to(device)

    model_path = os.path.join(
        MODEL_PATH, "best_model.pth"
    )

    model.load_state_dict(
        torch.load(model_path,map_location=device)
    )

    model.eval()

    print("Model Loaded Successfully")

    #4.Load Validation dataset
    validation_dataset = AnimalDataset(
        VALIDATION_PATH,
        CLASSES,
        transform
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size = BATCH_SIZE,
        shuffle = False
    )

    print("Validation images:", len(validation_dataset))

    print("Validation batches: ", len(validation_loader))

    #5. Initialise error analysis variables
    
    misclassified_images = []

    image_index = 0
    
    class_total = Counter()

    class_errors = Counter()

    misclassification_frequency = Counter()

    all_predictions = []

    total_images = 0

    total_errors = 0

            #6. Generate predictions and identify errors

    with torch.no_grad():

        for batch_idx, (images, labels) in enumerate(
            validation_loader
        ):

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

            # Basic error analysis

            incorrect = predicted != labels

            total_images += labels.size(0)

            total_errors += incorrect.sum().item()


            #7. Individual prediction analysis

            for i, (actual, prediction) in enumerate(
                zip(labels, predicted)
            ):

                actual_class = CLASSES[actual.item()]

                predicted_class = CLASSES[prediction.item()]

                class_total[actual_class] += 1

                image_path = validation_dataset.image_paths[
                    image_index
                ]

                # Verify dataset label alignment

                assert validation_dataset.labels[
                    image_index
                ] == actual.item(), "Dataset label mismatch"

                # Extract confidence scores

                confidence_score = confidence[i].item()

                actual_probability = probabilities[
                    i, actual.item()
                ].item()

                # Determine prediction status

                is_correct = actual.item() == prediction.item()

                prediction_status = (
                    "Correct" if is_correct else "Incorrect"
                )

                # Create individual prediction record

                prediction_record = {

                    "Image Index": image_index,

                    "Image Name": os.path.basename(image_path),

                    "Image Path": image_path,

                    "Actual Class": actual_class,

                    "Predicted Class": predicted_class,

                    "Confidence (%)": round(
                        confidence_score * 100, 4
                    ),

                    "Actual Class Probability (%)": round(
                        actual_probability * 100, 4
                    ),

                    "Confidence Gap (pp)": round(
                        (confidence_score - actual_probability)
                        * 100, 4
                    ),

                    "Prediction Status": prediction_status

                }

                # Store every prediction

                all_predictions.append(prediction_record)

                # Store incorrect predictions separately

                if not is_correct:

                    class_errors[actual_class] += 1

                    misclassification_frequency[
                        (actual_class, predicted_class)
                    ] += 1

                    misclassified_images.append(
                        prediction_record.copy()
                    )

                image_index += 1
    #8. Overall Error analysis
    error_rate = (total_errors / total_images) * 100

    print("\n===== ERROR ANALYSIS =====")
    print(f"Total images: {total_images}")
    print(f"Correct predictions: {total_images - total_errors}")
    print(f"Incorrect predictions: {total_errors}")
    print(f"Error rate: {error_rate:.2f}%")
    #9. Class wise error analysis

    classwise_results = []
    for animal in CLASSES:
        total = class_total[animal]
        errors = class_errors[animal]
        correct = total - errors
        class_error_rate = (
            (errors / total) * 100 if total > 0 else 0 
        )

        classwise_results.append({
                "Animal" : animal,
                "Total Images" : total,
                "Correct Predictions" : correct,
                "Incorrect Predictions" : errors,
                "Error Rate (%)": round(class_error_rate, 2)
            })

        #10. Generate Dataframe 
    classwise_df = pd.DataFrame(classwise_results)
    print("\n===== CLASSWISE ERROR ANALYSIS =====")
    print(classwise_df.to_string(index=False))

        #11. Verify Class wise counts
    print("\n===== CLASSWISE COUNT VERIFICATION =====")
    print("Total image count matches: ",
        sum(class_total.values()) == total_images
        )
    print("Total error count matches: ",
            sum(class_errors.values()) == total_errors
        )

        #12. Save class wise results 
    os.makedirs(RESULTS_PATH, exist_ok=True)
    csv_path = os.path.join(
        RESULTS_PATH,
        "classwise_errors.csv"
        )
    classwise_df.to_csv(csv_path, index=False)
    print("\nClasswise error analysis saved successfully")
    print("Saved location: ", csv_path)

        #13. Misclassification frequency analysis

    misclassification_results = []

    for actual_class in CLASSES:

        for predicted_class in CLASSES:

            if actual_class != predicted_class:

                frequency = misclassification_frequency[
                    (actual_class, predicted_class)
                ]

                misclassification_results.append({
                    "Actual Class": actual_class,
                    "Predicted Class": predicted_class,
                    "Frequency": frequency
                })


    #14. Generate misclassification DataFrame

    misclassification_df = pd.DataFrame(
        misclassification_results
    )

    misclassification_df = misclassification_df.sort_values(
        by="Frequency",
        ascending=False
    ).reset_index(drop=True)

    print("\n===== MISCLASSIFICATION FREQUENCY =====")

    print(misclassification_df.to_string(index=False))


    #15. Verify misclassification counts

    print("\n===== MISCLASSIFICATION VERIFICATION =====")

    print(
        "Total misclassifications:",
        misclassification_df["Frequency"].sum()
    )

    print(
        "Misclassification count matches:",
        misclassification_df["Frequency"].sum() == total_errors
    )

    print(
        "Number of possible error pairs:",
        len(misclassification_df)
    )

    for animal in CLASSES:

        pair_errors = misclassification_df.loc[
            misclassification_df["Actual Class"] == animal,
            "Frequency"
        ].sum()

        print(
            f"{animal} error count matches:",
            pair_errors == class_errors[animal]
        )


    #16. Save misclassification results

    frequency_path = os.path.join(
        RESULTS_PATH,
        "misclassification_frequency.csv"
    )

    misclassification_df.to_csv(
        frequency_path,
        index=False
    )

    print("\nMisclassification results saved successfully")

    print("Saved location:", frequency_path)

        #17. Generate misclassified images DataFrame

    misclassified_df = pd.DataFrame(
        misclassified_images
    )

    print("\n===== MISCLASSIFIED IMAGE DETAILS =====")

    print(
        misclassified_df[
            [
                "Image Name",
                "Actual Class",
                "Predicted Class",
                "Confidence (%)",
                "Actual Class Probability (%)"
            ]
        ].head(10).to_string(index=False)
    )

        #18. Verify misclassified image records

    print("\n===== MISCLASSIFIED IMAGE VERIFICATION =====")

    print(
        "Total misclassified images:",
        len(misclassified_df)
    )

    print(
        "Error count matches:",
        len(misclassified_df) == total_errors
    )

    print(
        "All dataset images processed:",
        image_index == len(validation_dataset)
    )

    print(
        "Duplicate image indices:",
        misclassified_df["Image Index"].duplicated().sum()
    )

    print(
        "All image paths exist:",
        misclassified_df["Image Path"].map(
            os.path.isfile
        ).all()
    )

    print(
        "All records are misclassifications:",
        (
            misclassified_df["Actual Class"] !=
            misclassified_df["Predicted Class"]
        ).all()
    )

    # Verify individual class error counts

    for animal in CLASSES:

        stored_errors = (
            misclassified_df["Actual Class"] == animal
        ).sum()

        print(
            f"{animal} error count matches:",
            stored_errors == class_errors[animal]
        )

        #19. Save misclassified image details

    misclassified_path = os.path.join(
        RESULTS_PATH,
        "misclassified_images.csv"
    )

    misclassified_df.to_csv(
        misclassified_path,
        index=False
    )

    print("\nMisclassified image details saved successfully")

    print("Saved location:", misclassified_path)

        #20. Generate complete prediction confidence DataFrame

    prediction_df = pd.DataFrame(all_predictions)

    print("\n===== COMPLETE PREDICTION CONFIDENCE =====")

    print(
        "Total prediction records:",
        len(prediction_df)
    )

    # Display prediction counts across all classes

    prediction_summary = pd.crosstab(
        prediction_df["Actual Class"],
        prediction_df["Prediction Status"]
    ).reindex(
        index=CLASSES,
        columns=["Correct", "Incorrect"],
        fill_value=0
    )

    prediction_summary["Total"] = (
        prediction_summary["Correct"] +
        prediction_summary["Incorrect"]
    )

    print("\n===== PREDICTION RECORD SUMMARY =====")

    print(prediction_summary.to_string())

        #21. Verify complete prediction confidence records

    print("\n===== PREDICTION CONFIDENCE VERIFICATION =====")

    correct_records = (
        prediction_df["Prediction Status"] == "Correct"
    ).sum()

    incorrect_records = (
        prediction_df["Prediction Status"] == "Incorrect"
    ).sum()

    print(
        "Total records match:",
        len(prediction_df) == total_images
    )

    print(
        "Correct predictions:",
        correct_records
    )

    print(
        "Incorrect predictions:",
        incorrect_records
    )

    print(
        "Correct count matches:",
        correct_records == total_images - total_errors
    )

    print(
        "Incorrect count matches:",
        incorrect_records == total_errors
    )

    print(
        "Duplicate image indices:",
        prediction_df["Image Index"].duplicated().sum()
    )

    print(
        "Missing values:",
        prediction_df.isnull().sum().sum()
    )

    print(
        "Confidence scores valid:",
        prediction_df["Confidence (%)"].between(
            0, 100
        ).all()
    )

    print(
        "Actual class probabilities valid:",
        prediction_df["Actual Class Probability (%)"].between(
            0, 100
        ).all()
    )

    print(
        "Confidence gaps valid:",
        prediction_df["Confidence Gap (pp)"].between(
            0, 100
        ).all()
    )

    print(
        "Prediction status matches labels:",
        (
            (
                prediction_df["Actual Class"] ==
                prediction_df["Predicted Class"]
            ) ==
            (
                prediction_df["Prediction Status"] ==
                "Correct"
            )
        ).all()
    )

    print(
        "All image paths exist:",
        prediction_df["Image Path"].map(
            os.path.isfile
        ).all()
    )

    # Verify class-wise prediction records

    for animal in CLASSES:

        class_records = prediction_df[
            prediction_df["Actual Class"] == animal
        ]

        print(
            f"{animal} total count matches:",
            len(class_records) == class_total[animal]
        )

        #22. Save complete prediction confidence records

    prediction_path = os.path.join(
        RESULTS_PATH,
        "prediction_confidence.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print("\nPrediction confidence records saved successfully")

    print("Saved location:", prediction_path)


if __name__ == "__main__":
    main()






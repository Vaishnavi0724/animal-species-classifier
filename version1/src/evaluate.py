import os
import csv
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import(
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import(
    MODEL_PATH,
    RESULTS_PATH,
    CLASSES
)

from model import AnimalCNN
from dataset_loader import get_test_dataloader

#1. Main Evaluation Function
def main():
    #2. Devicee configuration
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evalaution Device: ", device)

    #3. Load test dataset
    test_loader = get_test_dataloader()

    print("Testing images: ", len(test_loader.dataset))
    print("Testing batches: ", len(test_loader))

    #4. Initalize CNN architecture
    model = AnimalCNN().to(device)

    #5 Define checkpoint path
    checkpoint_path = os.path.join(
        MODEL_PATH,
        "best_model.pth"
    )

    #6. Verify Checkpoint existence
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Model not found: {checkpoint_path}"
        )

    #7. load trained weights and biases
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location = device,
            weights_only = True
        )
    )

    print("Best Model loaded successfully")

    #8. Set evaluation mode
    model.eval()

    #9. Define loss function
    criterion = nn.CrossEntropyLoss()

    #10. Initialize evaluation variables
    test_running_loss = 0.0
    test_correct = 0
    test_total = 0

    all_labels = []
    all_predictions = []

    #11. Disable Gradient Descent
    with torch.no_grad():

        #12. testing loop
        for batch, (images,labels) in enumerate(test_loader):

            #12.1 move to dataset to device
            images = images.to(device)
            labels = labels.to(device)

            #12.2 Forward propagation
            outputs = model(images)

            #12.3 Calculate test loss
            loss = criterion(outputs, labels)

            #12.4 Accumulate loss
            test_running_loss += (
                loss.item() * labels.size(0)
            )

            #12.5 Generate predictions
            predicted = torch.argmax(
                outputs,
                dim = 1
            )

            #12.6 Count Toatl images
            test_total += labels.size(0)

            #12.7 Correct Predictions
            test_correct += (
                predicted == labels
            ).sum().item()

            #12.8 store actual labels
            all_labels.extend(
                labels.cpu().tolist()
            )

            #12.9 Store predicted labels
            all_predictions.extend(
                predicted.cpu().tolist()
            )

            #12.10 Display evaluation progress
            if(batch+1) % 10 == 0:
                print(
                    f"Test Batch: "
                    f"[{batch+1}/{len(test_loader)}]"
                )

    #13. Calculate Final metrics
    test_loss = test_running_loss / test_total

    test_accuracy = (
        100 *  test_correct / test_total
    )

    #14. Display evaluation Results
    print("\n" + "=" *45)
    
    print("FINAL TEST RESULTS")
    print("=" * 45)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}%")
    print("Total Images:", test_total)
    print("Correct Predictions:", test_correct)
    print("Incorrect Predictions:", test_total - test_correct)

    print("=" * 45)

    #15. Define Class indices
    class_indices = list(range(len(CLASSES)))

    #16. Generate Classification report
    report = classification_report(
        all_labels,
        all_predictions,
        labels = class_indices,
        target_names = CLASSES,
        digits = 4,
        zero_division = 0
    )

    print("/nClassification Report/n")
    print(report)

    #17.  Generate Confusion Maatrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=class_indices
    )

    print("/nConfusion matrix/n")
    print(cm)

    #18. Create Results directory
    os.makedirs(
        RESULTS_PATH,
        exist_ok=True
    )

    #19. Save Test metrics
    metrics_path = os.path.join(
        RESULTS_PATH,
        "test_metrics.csv"
    )

    with open(metrics_path,"w",newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Metrics", "Values"])

        writer.writerows([
            ["Test Loss", test_loss],
            ["Test Accuracy (%)", test_accuracy],
            ["Total Images", test_total],
            ["Correct Predictions", test_correct],
            ["Incorrect Predictions",
             test_total - test_correct]
        ])

    #20 Saving Classification Report
    report_path = os.path.join(
        RESULTS_PATH,
        "classification_report.txt"
    )

    with open(report_path, "w") as file:
        file.write(report)


    #21. Save Confusion Matrix
    matrix_path = os.path.join(
        RESULTS_PATH,
        "confusion_matrix.csv"
    )

    with open(matrix_path,"w",newline="") as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual/Predicted"] + list(CLASSES)
        )

        for class_name, row in zip(CLASSES, cm):
            writer.writerow(
                [class_name] + row.tolist()
            ) 

    #22. Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(8,6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels = CLASSES
    )

    display.plot(
        ax = ax,
        cmap = "Blues",
        values_format = "d"
    )
    plt.title("Animal Species Classifier- Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_PATH,
            "confusion_matrix.png"
        ),
        dpi = 300
    )

    # 23. Evaluation completion
    print("\nEvaluation completed successfully!")
    print("Results saved in:", RESULTS_PATH)

    plt.show()
    plt.close(fig)

# 24. Execute main function
if __name__ == "__main__":
    main()






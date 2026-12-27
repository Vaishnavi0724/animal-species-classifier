#1. import required libaries
import os
import csv
import random
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    RANDOM_SEED,
    EPOCHS,
    LEARNING_RATE,
    MODEL_PATH,
    RESULTS_PATH
)

from model import AnimalCNN
from dataset_loader import get_dataloaders

#2. Main training function
def main():

    #3. Set random seed

    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    #4. Device configuration
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training Device : ", device)
    # Load training and validation datasets
    train_loader, validation_loader = get_dataloaders()

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    #5. Initialize the CNN model

    model = AnimalCNN().to(device)

    #6. Define Loss function

    criterion =  nn.CrossEntropyLoss()

    #7. Define Optimizer

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    #8. Create output directories
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(RESULTS_PATH, exist_ok=True)

    #9. Initializing Training history
    history = []

    #10. Early Stopping Configuration
    best_val_loss = float("inf")
    patience = 5
    counter = 0

    #Temporarily use 1 epoch to test the pipeline
    #Change to epochs for complete training

    num_epochs = EPOCHS

    #11. Epoch Loop
    for epoch in range(num_epochs):

        #11.1 Training Phase
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        #12. Training Loop
        for batch, (images, labels) in enumerate(train_loader):
            #12.1 Move data to device
            images = images.to(device)
            labels = labels.to(device)

            #12.2 Reset Gradients
            optimizer.zero_grad()

            #12.3 Forward Propagation
            outputs = model(images)

            #12.4 Compute Loss
            loss = criterion(outputs, labels)

            #12.5 Backward Propagation
            loss.backward()

            #12.6 Update weights
            optimizer.step()

            #12.7 Accumlating training loss
            running_loss += loss.item() * labels.size(0)

            #12.8 Calculate predictions
            predicted = torch.argmax(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            #12.9 Display batch progress
            if(batch + 1) %20 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] "
                    f"Batch [{batch+1}/{len(train_loader)}] "
                    f"Loss : {loss.item(): .4f}",
                    flush = True
                )

        #13. Calculate Training Metrics
        train_loss = running_loss / total
        train_accuracy =  100 * correct / total

        #Validation Phase

        #14. Evaluation Mode
        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        #15. Disable Gradient calculation
        with torch.no_grad():

            #16. Validation Loop
            for images, labels in validation_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * labels.size(0)

                predicted = torch.argmax(outputs, dim=1)

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()

        #17. Calculate validation Metrics
        val_loss = val_running_loss / val_total
        val_accuracy = 100 * val_correct / val_total

        #18. Display Epoch metrics
        print("\n" + "=" * 45)
        print(f"Epoch: {epoch+1}/{num_epochs}")
        print(f"Training Loss: {train_loss: .4f}")
        print(f"Training Accuracy: {train_accuracy: .2f}%")
        print(f"Validation Loss: {val_loss: .4f}")
        print(f"Validation Accuracy: {val_accuracy: .2f}%")
        print("=" * 45 + "\n")

        #19. Record Training History
        history.append([
            epoch+1,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        ])

        #19.1 save History after each epoch
        history_path = os.path.join(
            RESULTS_PATH,
            "training_history.csv"
        )

        with open(history_path, "w" , newline="") as file:
            writer = csv.writer(file)

            writer.writerow([
                "Epoch",
                "Train Loss",
                "Train Accuracy",
                "Validation Loss",
                "Validation Accuracy"
            ])
            writer.writerows(history)

        #20. save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0

            torch.save(
                model.state_dict(),
                os.path.join(
                    MODEL_PATH,
                    "best_model.pth"
                )
            )

            print("Best model saved successfully!")

        else:
            counter += 1
            print(
                f"Early stopping counter: "
                f"{counter}/{patience}"
            )

        #21. Early Stopping
        if counter >= patience:
            print("Early stopping Activated!")
            break

    #22. Training Completion
    print("\nTraining Completed Successfully!")
    print("Model saved in: ", MODEL_PATH)
    print("Training history saved in: ", RESULTS_PATH)

#23. Execute the main function
if __name__ == "__main__":
    main()




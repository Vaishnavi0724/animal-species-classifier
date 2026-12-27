import os
import torch
import pandas as pd

from datetime import datetime
from model import AnimalCNN
from config import MODEL_PATH, RESULTS_PATH


def main():

    # 1. Load training history

    history_path = os.path.join(
        RESULTS_PATH, "training_history_20epochs.csv"
    )

    history = pd.read_csv(history_path)

    print("\nCSV file path:")
    print(os.path.abspath(history_path))

    print("\nTotal recorded epochs:", len(history))

    print("\nComplete training history:")
    print(history.to_string(index=False))

    print("\n===== TOP 5 EPOCHS BY VALIDATION LOSS =====")

    print(
    history.sort_values(
        by="Validation Loss",
        ascending=True
    ).head(5)
)

   

    print("CSV columns:", history.columns.tolist())


    # 2. Identify the best training epoch

    best_epoch = history.loc[
        history["Validation Loss"].idxmin()
    ]

    print("\n===== BEST EPOCH =====")

    print(best_epoch)

    print("Best epoch number:",
          int(best_epoch["Epoch"]))

    print("Minimum validation loss:",
          best_epoch["Validation Loss"])

    print("Corresponding validation accuracy:",
          best_epoch["Validation Accuracy"])


    # 3. Verify checkpoint path

    checkpoint_path = os.path.join(
        MODEL_PATH, "best_model.pth"
    )

    print("\n===== CHECKPOINT DETAILS =====")

    print("Checkpoint path:",
          os.path.abspath(checkpoint_path))

    print("Checkpoint exists:",
          os.path.exists(checkpoint_path))

    if not os.path.exists(checkpoint_path):

        print("Checkpoint file not found!")

        return


    # 4. Check modification date and file size

    modified_time = os.path.getmtime(
        checkpoint_path
    )

    print("Last modified:",
          datetime.fromtimestamp(modified_time))

    print("File size:",
          os.path.getsize(checkpoint_path),
          "bytes")


    # 5. Initialize CNN architecture

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    model = AnimalCNN().to(device)


    # 6. Load saved checkpoint

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    print("Checkpoint loaded successfully!")


    # 7. Inspect saved weights and biases

    print("\n===== SAVED PARAMETERS =====")

    for name, parameter in checkpoint.items():

        print(name, parameter.shape)


    # 8. Calculate total model parameters

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal model parameters:",
          total_parameters)


    print("\n===== CHECKPOINT INSPECTION COMPLETED =====")


if __name__ == "__main__":
    main()
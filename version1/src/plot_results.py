import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

#Define results directory
RESULTS_PATH = Path(__file__).resolve().parent.parent / "results"

#Read training History
df = pd.read_csv(RESULTS_PATH / "training_history.csv")

df.columns = [
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy"
]

# Convert all columns into numeric values
df = df.apply(pd.to_numeric, errors="raise")

print(df.head())
print(df.shape)
print(df.dtypes)

#-------------------------------------
#1. Training and Validation Loss
#-------------------------------------

plt.figure(figsize=(10,6))

plt.plot(
    df["epoch"],
    df["train_loss"],
    label = "Training Loss",
    marker = "o"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    label = "Validation Loss",
    marker = "D"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.xticks(df["epoch"])
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    RESULTS_PATH /"loss_curve.png",
    dpi = 300
)

plt.show()
plt.close()

#------------------------------------
#2. Training and Validation Accuracy
#------------------------------------

plt.figure(figsize=(10,6))
plt.plot(
    df["epoch"],
    df["train_accuracy"],
    label = "Training Accuracy",
    marker = "o"
)

plt.plot(
    df["epoch"],
    df["val_accuracy"],
    label = "Validation Accuarcy",
    marker = "D"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuarcy")
plt.xticks(df["epoch"])
plt.legend()
plt.grid(True)
plt.tight_layout

plt.savefig(
    RESULTS_PATH /"accuracy_curve.png",
    dpi = 300
)

plt.show()
plt.close("all")

print("Learning Curves generated successfully")



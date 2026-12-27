import os

#1. Project_path
PROJECT_PATH = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

#2.Dataset path
DATASET_PATH = os.path.join(
    PROJECT_PATH, "dataset"
)

TRAIN_PATH = os.path.join(
    DATASET_PATH, "train"
)

VALIDATION_PATH = os.path.join(
    DATASET_PATH, "processed_validation_224"
)

TEST_PATH = os.path.join(
    DATASET_PATH, "test"
)


#3. Animal classes
CLASSES = [
     "cat",
    "dog",
    "elephant",
    "horse",
    "lion"
]

NUM_CLASSES = len(CLASSES)

# 4. Image Settings
IMAGE_SIZE = (224, 224)
IMAGE_CHANNELS = 3

# 5. Dataset Settings
BATCH_SIZE = 32
RANDOM_SEED = 42

# 6. CNN Training Settings
EPOCHS = 20
LEARNING_RATE = 0.001

# 7. Output Paths
MODEL_PATH = os.path.join(
    PROJECT_PATH, "models"
)

RESULTS_PATH = os.path.join(
    PROJECT_PATH, "results"
)

#8. Trained model Checkpoint path
BEST_MODEL_PATH = os.path.join(
    MODEL_PATH, "best_model.pth"
)

#9. Experiment directory paths
EXPERIMENT_PATH = os.path.join(
    PROJECT_PATH, "experiments"
)

MASK_PATH = os.path.join(
    EXPERIMENT_PATH, "masks"
)

BACKGROUND_PATH = os.path.join(
    EXPERIMENT_PATH, "background_bias"
)

VISIBILITY_PATH = os.path.join(
    EXPERIMENT_PATH, "partial_visibility"
)

REPLACEMENT_BACKGROUND_PATH = os.path.join(
    EXPERIMENT_PATH, "replacement_background"
)

EXPERIMENT_RESULTS_PATH = os.path.join(
    RESULTS_PATH, "experiments"
)

EXPERIMENT_PLOTS_PATH = os.path.join(
    EXPERIMENT_RESULTS_PATH, "plots"
)

#10. Investigation classes
TARGET_CLASS = "elephant"
CONFUSED_CLASS = "lion"

#11. Background Bias Settings
BACKGROUND_COLOR = (128,128,128)
BACKGROUND_CONDITIONS = [
    "original",
    "background_removed",
    "background_replaced",
    "background_only"
]

#12. Partial Visibility Settings
OCCLUSION_LEVELS = [0,25,50,75]
OCCLUSION_POSITIONS = [
    "top",
    "bottom",
    "left",
    "right"
]
OCCLUSION_COLOR = (128,128,128)

#13. Statistical testing settings
SIGNIFICANCE_LEVEL = 0.05
CONFIDENCE_LEVEL = 0.95

#14. Experiment output file paths
BASELINE_CSV = os.path.join(
    EXPERIMENT_RESULTS_PATH, "baseline_predictions.csv"
)

BACKGROUND_CSV = os.path.join(
    EXPERIMENT_RESULTS_PATH, "backgound_results.csv"
)

VISIBILITY_CSV = os.path.join(
    EXPERIMENT_RESULTS_PATH, "visibility_results.csv"
)

STATISTICAL_TEST_CSV = os.path.join(
    EXPERIMENT_RESULTS_PATH , "statistical_tests.csv"
)

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(EXPERIMENT_PATH, exist_ok=True)
os.makedirs(MASK_PATH,exist_ok=True)
os.makedirs(BACKGROUND_PATH,exist_ok=True)
os.makedirs(VISIBILITY_PATH,exist_ok=True)
os.makedirs(REPLACEMENT_BACKGROUND_PATH,exist_ok=True)
os.makedirs(EXPERIMENT_RESULTS_PATH,exist_ok=True)
os.makedirs(EXPERIMENT_PLOTS_PATH,exist_ok=True)

# 17. Segmentation settings

DETECTION_THRESHOLD = 0.5

MASK_THRESHOLD = 0.5

SEGMENTATION_PREVIEW_PATH = os.path.join(
    EXPERIMENT_PATH, "segmentation_previews"
)

SEGMENTATION_CSV = os.path.join(
    EXPERIMENT_RESULTS_PATH, "segmentation_results.csv"
)

os.makedirs(
    SEGMENTATION_PREVIEW_PATH,
    exist_ok=True
)

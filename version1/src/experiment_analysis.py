
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from math import comb

from config import (
    BASELINE_CSV,
    BACKGROUND_CSV,
    VISIBILITY_CSV,
    EXPERIMENT_RESULTS_PATH,
    EXPERIMENT_PLOTS_PATH,
    TARGET_CLASS,
    CONFUSED_CLASS,
    RANDOM_SEED,
    SIGNIFICANCE_LEVEL
)


# ==================================================
# 2. LOAD EXPERIMENTAL RESULTS
# ==================================================

baseline = pd.read_csv(BASELINE_CSV)

background = pd.read_csv(BACKGROUND_CSV)

visibility = pd.read_csv(VISIBILITY_CSV)

print("Baseline records:", len(baseline))
print("Background records:", len(background))
print("Visibility records:", len(visibility))

os.makedirs(EXPERIMENT_PLOTS_PATH, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)


# ==================================================
# 3. EXACT MCNEMAR TEST
# ==================================================

def mcnemar_test(b, c):

    n = b + c

    if n == 0:
        return 1.0

    probability = sum(
        comb(n, i)
        for i in range(min(b, c) + 1)
    ) / (2 ** n)

    p_value = min(1.0, 2 * probability)

    return p_value


# ==================================================
# 4. BOOTSTRAP CONFIDENCE INTERVAL
# ==================================================

def bootstrap_ci(difference):

    samples = rng.choice(
        difference,
        size=(5000, len(difference)),
        replace=True
    )

    means = samples.mean(axis=1) * 100

    lower, upper = np.percentile(
        means, [2.5, 97.5]
    )

    return lower, upper


# ==================================================
# 5. STATISTICAL COMPARISON FUNCTION
# ==================================================

def compare_predictions(original, modified, experiment, condition):

    paired = original.merge(
        modified,
        on="Image Name",
        suffixes=("_original", "_modified"),
        validate="one_to_one"
    )

    if len(paired) != len(modified) or len(paired) == 0:
        raise ValueError("Incomplete image matching.")

    original_class = paired[
        "Predicted Class_original"
    ].to_numpy()

    modified_class = paired[
        "Predicted Class_modified"
    ].to_numpy()

    original_correct = original_class == TARGET_CLASS

    modified_correct = modified_class == TARGET_CLASS

    original_lion = original_class == CONFUSED_CLASS

    modified_lion = modified_class == CONFUSED_CLASS

    # Incorrect to correct

    corrected = int(np.sum(
        ~original_correct & modified_correct
    ))

    # Correct to incorrect

    newly_incorrect = int(np.sum(
        original_correct & ~modified_correct
    ))

    # Lion to another class

    lost_lion = int(np.sum(
        original_lion & ~modified_lion
    ))

    # Another class to lion

    new_lion = int(np.sum(
        ~original_lion & modified_lion
    ))

    # McNemar tests

    recall_p = mcnemar_test(
        corrected, newly_incorrect
    )

    lion_p = mcnemar_test(
        lost_lion, new_lion
    )

    # Paired differences

    recall_difference = (
        modified_correct.astype(int)
        - original_correct.astype(int)
    )

    lion_difference = (
        modified_lion.astype(int)
        - original_lion.astype(int)
    )

    # Confidence intervals

    recall_lower, recall_upper = bootstrap_ci(
        recall_difference
    )

    lion_lower, lion_upper = bootstrap_ci(
        lion_difference
    )

    return {

        "Experiment": experiment,

        "Condition": condition,

        "Total Images": len(paired),

        "Original Recall":
            original_correct.mean() * 100,

        "Modified Recall":
            modified_correct.mean() * 100,

        "Recall Change":
            recall_difference.mean() * 100,

        "Recall CI Lower": recall_lower,

        "Recall CI Upper": recall_upper,

        "Corrected Predictions": corrected,

        "New Incorrect Predictions": newly_incorrect,

        "Recall P Value": recall_p,

        "Original Lion Rate":
            original_lion.mean() * 100,

        "Modified Lion Rate":
            modified_lion.mean() * 100,

        "Lion Rate Change":
            lion_difference.mean() * 100,

        "Lion CI Lower": lion_lower,

        "Lion CI Upper": lion_upper,

        "Lost Lion Predictions": lost_lion,

        "New Lion Predictions": new_lion,

        "Lion P Value": lion_p,

        "Mean Confidence":
            paired["Confidence_modified"].mean(),

        "Mean Elephant Probability":
            paired["Elephant Probability_modified"].mean(),

        "Mean Lion Probability":
            paired["Lion Probability_modified"].mean()

    }


# ==================================================
# 6. BACKGROUND BIAS STATISTICAL TESTING
# ==================================================

results = []

background_original = background[
    background["Condition"] == "Original"
]

for condition, group in background.groupby("Condition"):

    if condition in ["Original", "Background Only"]:
        continue

    result = compare_predictions(
        background_original,
        group,
        "Background Bias",
        condition
    )

    results.append(result)


# ==================================================
# 7. PARTIAL VISIBILITY STATISTICAL TESTING
# ==================================================

visibility_original = visibility[
    visibility["Occlusion Level"] == 0
]

for (level, position), group in visibility.groupby(
    ["Occlusion Level", "Position"]
):

    if level == 0:
        continue

    condition = f"{level}% {position}"

    result = compare_predictions(
        visibility_original,
        group,
        "Partial Visibility",
        condition
    )

    result["Occlusion Level"] = level

    result["Position"] = position

    results.append(result)


# ==================================================
# 8. MULTIPLE COMPARISON CORRECTION
# ==================================================

results_df = pd.DataFrame(results)

total_tests = len(results_df) * 2

results_df["Adjusted Recall P"] = (
    results_df["Recall P Value"] * total_tests
).clip(upper=1)

results_df["Adjusted Lion P"] = (
    results_df["Lion P Value"] * total_tests
).clip(upper=1)

results_df["Recall Significant"] = (
    results_df["Adjusted Recall P"] < SIGNIFICANCE_LEVEL
)

results_df["Lion Significant"] = (
    results_df["Adjusted Lion P"] < SIGNIFICANCE_LEVEL
)


# ==================================================
# 9. SEGMENTATION SELECTION BIAS ANALYSIS
# ==================================================

included_names = set(
    background_original["Image Name"]
)

included = baseline[
    baseline["Image Name"].isin(included_names)
]

excluded = baseline[
    ~baseline["Image Name"].isin(included_names)
]

selection_results = []

for name, group in [
    ("All Images", baseline),
    ("Included Images", included),
    ("Excluded Images", excluded)
]:

    selection_results.append({

        "Group": name,

        "Total Images": len(group),

        "Elephant Recall": (
            group["Predicted Class"] == TARGET_CLASS
        ).mean() * 100,

        "Lion Prediction Rate": (
            group["Predicted Class"] == CONFUSED_CLASS
        ).mean() * 100,

        "Mean Confidence":
            group["Confidence"].mean()

    })

selection_df = pd.DataFrame(selection_results)


# ==================================================
# 10. SAVE STATISTICAL RESULTS
# ==================================================

statistical_path = os.path.join(
    EXPERIMENT_RESULTS_PATH,
    "statistical_tests.csv"
)

selection_path = os.path.join(
    EXPERIMENT_RESULTS_PATH,
    "selection_bias_analysis.csv"
)

results_df.to_csv(
    statistical_path,
    index=False
)

selection_df.to_csv(
    selection_path,
    index=False
)


# ==================================================
# 11. DISPLAY STATISTICAL RESULTS
# ==================================================

print("\n===== STATISTICAL TEST RESULTS =====")

display_columns = [
    "Experiment",
    "Condition",
    "Original Recall",
    "Modified Recall",
    "Recall Change",
    "Adjusted Recall P",
    "Recall Significant",
    "Lion Rate Change",
    "Adjusted Lion P",
    "Lion Significant"
]

print(
    results_df[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\n===== SELECTION BIAS ANALYSIS =====")

print(
    selection_df.round(2).to_string(index=False)
)


# ==================================================
# 12. BACKGROUND BIAS GRAPH
# ==================================================

bg = results_df[
    results_df["Experiment"] == "Background Bias"
]

plt.figure(figsize=(11, 6))

plt.bar(
    bg["Condition"],
    bg["Modified Recall"],
    color="steelblue"
)

plt.axhline(
    bg["Original Recall"].iloc[0],
    color="red",
    linestyle="--",
    label="Original Recall"
)

plt.title("Background Conditions vs Elephant Recall")

plt.ylabel("Elephant Recall (%)")

plt.xticks(rotation=25, ha="right")

plt.ylim(0, 100)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        EXPERIMENT_PLOTS_PATH,
        "background_recall.png"
    ),
    dpi=200
)

plt.close()


# ==================================================
# 13. PARTIAL VISIBILITY GRAPH
# ==================================================

vis = results_df[
    results_df["Experiment"] == "Partial Visibility"
]

plt.figure(figsize=(10, 6))

for position, group in vis.groupby("Position"):

    group = group.sort_values("Occlusion Level")

    levels = [0] + group["Occlusion Level"].tolist()

    recall = (
        [group["Original Recall"].iloc[0]]
        + group["Modified Recall"].tolist()
    )

    plt.plot(
        levels,
        recall,
        marker="o",
        label=position
    )

plt.title("Partial Visibility vs Elephant Recall")

plt.xlabel("Occlusion Percentage")

plt.ylabel("Elephant Recall (%)")

plt.xticks([0, 25, 50, 75])

plt.ylim(0, 100)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        EXPERIMENT_PLOTS_PATH,
        "visibility_recall.png"
    ),
    dpi=200
)

plt.close()


# ==================================================
# 14. ELEPHANT TO LION MISCLASSIFICATION GRAPH
# ==================================================

plt.figure(figsize=(12, 9))

colors = [
    "seagreen" if value < 0 else "indianred"
    for value in results_df["Lion Rate Change"]
]

plt.barh(
    results_df["Condition"],
    results_df["Lion Rate Change"],
    color=colors
)

plt.axvline(0, color="black")

plt.title("Change in Elephant-to-Lion Misclassification")

plt.xlabel("Change in Percentage Points")

plt.tight_layout()

plt.savefig(
    os.path.join(
        EXPERIMENT_PLOTS_PATH,
        "lion_misclassification.png"
    ),
    dpi=200
)

plt.close()


# ==================================================
# 15. SELECTION BIAS GRAPH
# ==================================================

selection_df.set_index("Group")[
    ["Elephant Recall", "Lion Prediction Rate"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "orange"]
)

plt.title("Segmentation Selection Bias Analysis")

plt.ylabel("Percentage")

plt.xticks(rotation=0)

plt.ylim(0, 100)

plt.tight_layout()

plt.savefig(
    os.path.join(
        EXPERIMENT_PLOTS_PATH,
        "selection_bias.png"
    ),
    dpi=200
)

plt.close()


# ==================================================
# 16. FINAL VERIFICATION
# ==================================================

print("\n===== ANALYSIS COMPLETED =====")

print("Experimental comparisons:", len(results_df))

print("Statistical tests performed:", total_tests)

print("Statistical results:", statistical_path)

print("Selection bias results:", selection_path)

print("Graphs saved at:", EXPERIMENT_PLOTS_PATH)
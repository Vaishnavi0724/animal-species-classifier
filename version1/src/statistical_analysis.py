import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import RESULTS_PATH, CLASSES

#2. Descriptive Statistical Analysis
def calculate_statistics(values):
    values = pd.Series(values, dtype="float")
    if values.empty:
        return {"Count" : 0}

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5*iqr
    upper_bound = q3 + 1.5*iqr

    outliers = values[
        (values < lower_bound)|
        (values > upper_bound)
    ]

    return {
        "Count" : len(values),
        "Mean" : values.mean(),
        "Median" : values.median(),
        "Variance" : values.var(ddof=0),
        "Standard Deviation" : values.std(ddof=0),
        "Minimum" : values.min(),
        "Maximum" : values.max(),
        "Range" : values.max() - values.min(),
        "10th Perceentile" : values.quantile(0.10),
        "Q1" : q1,
        "Q2" : values.median(),
        "Q3" : q3,
        "90th Percentile" : values.quantile(0.90),
        "IQR" : iqr,
        "Lower Bound" : lower_bound,
        "Upper Bound" : upper_bound,
        "Outliers Count"  : len(outliers)
    }

#3. Main function and data Handling
def main():
    confidence_path = (
        Path(__file__).resolve().parents[1]
        / "RESULTS"
        / "prediction_confidence.csv"
    )

    if not os.path.isfile(confidence_path):

        raise FileNotFoundError(
            "Prediction confidence file not found at: "
        )

    df = pd.read_csv(confidence_path)
    print("\n===== Data Loading =====")
    print("Dataset Loading Successfully")
    print("Total records: ", len(df))
    print("Columns: ", len(df.columns))
    print("Columns: ", df.columns.tolist())

    #4. Data Verification
    print("\n===== Data Verification =====")
    required_columns = [
        "Image Index",
        "Actual Class",
        "Predicted Class",
        "Confidence (%)",
        "Actual Class Probability (%)",
        "Confidence Gap (pp)",
        "Prediction Status"
    ]

    assert all(
        column in df.columns 
        for column in required_columns
    ), "Required columns are missing"

    assert not df.empty, "Dataset is Empty"

    assert df.isnull().sum().sum() == 0, \
    "Missing Values detected"

    assert df["Image Index"].duplicated().sum() == 0, \
    "Duplicate Image Index detected"

    assert df["Confidence (%)"].between(20, 100).all(), \
    "Invalid Confidence Scores"

    assert df["Actual Class Probability (%)"].between(0, 100).all(), \
    "Invalid Actual Class Probability"

    assert df["Confidence Gap (pp)"].between(0, 100).all(), \
    "Invalid Confidence Gap"

    assert df["Actual Class"].isin(CLASSES).all(), \
    "Invalid Actual Class"

    assert df["Predicted Class"].isin(CLASSES).all(), \
    "Invalid Predicted class"

    expected_status = np.where(
        df["Actual Class"] == df["Predicted Class"],
        "Correct",
        "Incorrect"
    )

    assert (
        df["Prediction Status"] == expected_status
    ).all(), "Prediction Status mismatch"

    print("All data verification checks passed successfully")

    #5. Separate prediction groups
    correct_df = df[
        df["Prediction Status"] == "Correct"
    ].copy()

    incorrect_df = df[
        df["Prediction Status"] == "Incorrect"
    ].copy()

    print("\n===== Prediction Groups =====")
    print("TotalPredictions: ", len(df))
    print("Correct Predictions: ", len(correct_df))
    print("Incorrect Predictions: ", len(incorrect_df))

    #6. Overall Descriptive statistical Analysis
    overall_results = []
    prediction_groups = {
        "All Predictions" : df,
        "Correct Predictions" : correct_df,
        "Incorrect Predictions" : incorrect_df
    }

    for group_name, group_df in prediction_groups.items():
        statistics = calculate_statistics(
            group_df["Confidence (%)"]
        )

        overall_results.append({
            "Prediction Group" : group_name,
            **statistics 
        })

    overall_statistics_df = pd.DataFrame(
        overall_results
    )

    print("\n===== Overall Confidence Statistics =====")
    print(
        overall_statistics_df.round(4).to_string(
            index=False
        )
    )

    overall_statistics_df.round(4).to_csv(
        os.path.join(
            RESULTS_PATH,
            "confidence_statistics.csv"
        ),

        index=False
    )

    #7. Class wise confidence statistics
    classwise_results = []
    for animal in CLASSES:
        animal_df = df[
            df["Actual Class"] == animal
        ]
        for group_name in[
            "All",
            "Correct",
            "Incorrect"
        ]:
            if group_name == "All":
                group_df = animal_df

            else:
                group_df = animal_df[
                    animal_df["Prediction Status"] 
                    == group_name
                ]
            statistics = calculate_statistics(
                group_df["Confidence (%)"]
            )

            classwise_results.append({
                "Animal" : animal,
                "Prediction Group" : group_name,
                **statistics
            })

    classwise_statistics_df = pd.DataFrame(
        classwise_results
    )

    print("\n===== Classwise Confidence Statistics =====")
    print(
        classwise_statistics_df.round(4).to_string(
            index=False
        )
    )
    classwise_statistics_df.round(4).to_csv(
        os.path.join(
            RESULTS_PATH,
            "classwise_confidence_statistics.csv"
        ),
        index=False
    )

    #8. Misclassification pair confidence statistics
    pairwise_results = []
    for actual_class in CLASSES:
        for predicted_class in CLASSES:
            if actual_class == predicted_class:
                continue
            pair_df = incorrect_df[
                (incorrect_df["Actual Class"] 
                 == actual_class)

                 &

                 (incorrect_df["Predicted Class"]
                  == predicted_class)
            ]

            statistics = calculate_statistics(
                pair_df["Confidence (%)"]
            )

            pairwise_results.append({
                "Actual Class" : actual_class,
                "Predicted Class" : predicted_class,
                **statistics
            }
            )
    pairwise_statistics_df = pd.DataFrame(
        pairwise_results
    )

    pairwise_statistics_df = (
        pairwise_statistics_df.sort_values(
            by="Count",
            ascending=False
        )
    )
    print("\n===== Pairwise Confidence Statistics ======")
    print(
        pairwise_statistics_df.round(4).to_string(
            index=False
        )
    )
    pairwise_statistics_df.round(4).to_csv(
        os.path.join(
            RESULTS_PATH,
            "pairwise_confidence.csv"
        ),
        index=False
    )

    #9.Confidence distribution Analysis
    confidence_labels = [
        "Low",
        "Moderate",
        "High",
        "Very High"
    ]

    df["Confidence Category"] = pd.cut(
        df["Confidence (%)"],
        bins=[0, 50, 70, 90,np.inf],
        labels=confidence_labels,
        right=False
    )

    confidence_distribution = pd.crosstab(
        df["Confidence Category"],
        df["Prediction Status"]
    ).reindex(
        index = confidence_labels,
        columns = ["Correct", "Incorrect"],
        fill_value = 0
    )
    confidence_distribution["Total"] = (
        confidence_distribution["Correct"] +
        confidence_distribution["Incorrect"]
    )
    confidence_distribution["Error Rate (%)"] = (
        confidence_distribution["Incorrect"] /
        confidence_distribution["Total"].replace(
            0,np.nan
        )
    )*100

    #10. high Confidence error Analysis
    high_confidence_errors = incorrect_df[
        incorrect_df["Confidence (%)"] >= 90
    ].sort_values(
        by="Confidence (%)",
        ascending=False
    )
    print("\n==== High Confidence errors ====")
    print(
        "Total errors with confidence >= 90%:",
        len(high_confidence_errors)
    )
    if len(incorrect_df) > 0:

        high_confidence_error_percentage = (

            len(high_confidence_errors) /

            len(incorrect_df)

        ) * 100

        print(

            "Percentage of all errors:",

            round(high_confidence_error_percentage, 4)

        )

    print("\nHigh-confidence errors by class:")

    print(

        high_confidence_errors["Actual Class"]

        .value_counts()

        .reindex(CLASSES, fill_value=0)

        .to_string()

    )

    high_confidence_errors.to_csv(

        os.path.join(
            RESULTS_PATH,
            "high_confidence_errors.csv"
        ),

        index=False

    )
        #11. Confidence gap statistical analysis

    gap_results = []

    gap_results.append({

        "Animal": "Overall",

        **calculate_statistics(
            incorrect_df["Confidence Gap (pp)"]
        )

    })

    for animal in CLASSES:

        animal_errors = incorrect_df[

            incorrect_df["Actual Class"] == animal

        ]

        gap_results.append({

            "Animal": animal,

            **calculate_statistics(
                animal_errors["Confidence Gap (pp)"]
            )

        })

    gap_statistics_df = pd.DataFrame(
        gap_results
    )

    print("\n===== CONFIDENCE GAP STATISTICS =====")

    print(

        gap_statistics_df.round(4).to_string(
            index=False
        )

    )

    gap_statistics_df.round(4).to_csv(

        os.path.join(
            RESULTS_PATH,
            "confidence_gap_statistics.csv"
        ),

        index=False

    )
        #12. Confidence outlier detection

    outlier_results = []

    for animal in CLASSES:

        animal_errors = incorrect_df[

            incorrect_df["Actual Class"] == animal

        ].copy()

        if animal_errors.empty:

            continue

        q1 = animal_errors[
            "Confidence (%)"
        ].quantile(0.25)

        q3 = animal_errors[
            "Confidence (%)"
        ].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr

        upper_bound = q3 + 1.5 * iqr

        outliers = animal_errors[

            (animal_errors["Confidence (%)"]
             < lower_bound)

            |

            (animal_errors["Confidence (%)"]
             > upper_bound)

        ].copy()

        outliers["Lower Bound"] = lower_bound

        outliers["Upper Bound"] = upper_bound

        outlier_results.append(outliers)

    if outlier_results:

        outlier_df = pd.concat(

            outlier_results,

            ignore_index=True

        )

    else:

        outlier_df = incorrect_df.iloc[0:0].copy()

        outlier_df["Lower Bound"] = np.nan

        outlier_df["Upper Bound"] = np.nan

    print("\n===== CONFIDENCE OUTLIER ANALYSIS =====")

    print("Total outliers:", len(outlier_df))

    print(

        outlier_df["Actual Class"]

        .value_counts()

        .reindex(CLASSES, fill_value=0)

        .to_string()

    )

    outlier_df.to_csv(

        os.path.join(
            RESULTS_PATH,
            "confidence_outliers.csv"
        ),

        index=False

    )
        #13. Confidence distribution histogram

    plt.figure(figsize=(10, 6))

    bins = np.linspace(20, 100, 21)

    plt.hist(

        correct_df["Confidence (%)"],

        bins=bins,

        density=True,

        alpha=0.6,

        color="green",

        label="Correct Predictions"

    )

    plt.hist(

        incorrect_df["Confidence (%)"],

        bins=bins,

        density=True,

        alpha=0.6,

        color="red",

        label="Incorrect Predictions"

    )

    plt.xlabel("Confidence (%)")

    plt.ylabel("Probability Density")

    plt.title("Correct vs Incorrect Confidence Distribution")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            RESULTS_PATH,
            "confidence_histogram.png"
        ),

        dpi=300

    )

    plt.close()

        #14. Class-wise incorrect confidence box plot

    class_confidence = [

        incorrect_df.loc[

            incorrect_df["Actual Class"] == animal,

            "Confidence (%)"

        ].values

        for animal in CLASSES

    ]

    plt.figure(figsize=(10, 6))

    plt.boxplot(

        class_confidence,

        tick_labels=CLASSES,

        patch_artist=True,

        showmeans=True

    )

    plt.xlabel("Animal Class")

    plt.ylabel("Confidence (%)")

    plt.title("Class-wise Incorrect Prediction Confidence")

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            RESULTS_PATH,
            "classwise_confidence_boxplot.png"
        ),

        dpi=300

    )

    plt.close()

        #15. Class-wise mean confidence comparison

    mean_comparison = df.pivot_table(

        index="Actual Class",

        columns="Prediction Status",

        values="Confidence (%)",

        aggfunc="mean"

    ).reindex(

        index=CLASSES,

        columns=["Correct", "Incorrect"]

    )

    mean_comparison.plot(

        kind="bar",

        figsize=(10, 6),

        color=["green", "red"]

    )

    plt.xlabel("Animal Class")

    plt.ylabel("Mean Confidence (%)")

    plt.title("Class-wise Correct vs Incorrect Confidence")

    plt.xticks(rotation=0)

    plt.ylim(0, 100)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            RESULTS_PATH,
            "classwise_mean_confidence.png"
        ),

        dpi=300

    )

    plt.close()

        #16. Confidence category visualization

    confidence_distribution[

        ["Correct", "Incorrect"]

    ].plot(

        kind="bar",

        figsize=(10, 6),

        color=["green", "red"]

    )

    plt.xlabel("Confidence Category")

    plt.ylabel("Number of Predictions")

    plt.title("Prediction Confidence Categories")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            RESULTS_PATH,
            "confidence_categories.png"
        ),

        dpi=300

    )

    plt.close()

        #17. Misclassification confidence heatmap

    confidence_matrix = incorrect_df.pivot_table(

        index="Actual Class",

        columns="Predicted Class",

        values="Confidence (%)",

        aggfunc="mean"

    ).reindex(

        index=CLASSES,

        columns=CLASSES

    )

    matrix_values = confidence_matrix.to_numpy(
        dtype=float
    )

    masked_matrix = np.ma.masked_invalid(
        matrix_values
    )

    plt.figure(figsize=(9, 7))

    cmap = plt.get_cmap("YlOrRd").copy()

    cmap.set_bad(color="lightgray")

    plt.imshow(

        masked_matrix,

        cmap=cmap,

        vmin=20,

        vmax=100

    )

    plt.colorbar(
        label="Mean Incorrect Confidence (%)"
    )

    plt.xticks(
        range(len(CLASSES)),
        CLASSES
    )

    plt.yticks(
        range(len(CLASSES)),
        CLASSES
    )
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            value = matrix_values[i, j]
            if np.isnan(value):
                label = "N/A"
            else:
                label = f"{value:.2f}"
            plt.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="black"
            )
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title("Misclassification Mean Confidence Heatmap")
    plt.tight_layout()
    plt.savefig(
        os.path.join(
            RESULTS_PATH,
            "misclassification_confidence_heatmap.png"
        ),
        dpi=300
    )
    plt.close()

        #18. Statistical result verification

    print("\n===== STATISTICAL ANALYSIS VERIFICATION =====")
    print(
        "Prediction group counts match:",
        len(correct_df) + len(incorrect_df) == len(df)
    )
    print(
        "Class-wise statistical groups:",
        len(classwise_statistics_df)
    )
    print(
        "Class-wise total counts match:",
        classwise_statistics_df.loc[
            classwise_statistics_df["Prediction Group"]
            == "All",
            "Count"
        ].sum() == len(df)
    )
    print(
        "Pair-wise statistical groups:",
        len(pairwise_statistics_df)
    )
    print(
        "Pair-wise error counts match:",
        pairwise_statistics_df["Count"].sum()
        == len(incorrect_df)
    )
    print(
        "Confidence distribution counts match:",
        confidence_distribution["Total"].sum()
        == len(df)
    )
    print(
        "High-confidence errors valid:",
        (
            high_confidence_errors["Confidence (%)"]
            >= 90
        ).all()
    )
    print("\n===== STATISTICAL ANALYSIS COMPLETED =====")
    print("All results saved to:", RESULTS_PATH)

#19. Main guard
if __name__ == "__main__":
    main()



    
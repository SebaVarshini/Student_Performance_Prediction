
import pandas as pd
import os

DATASET_PATH = "dataset/student_assessments.csv"

CRITERIA = {
    "ai_ml_fundamentals": 10,
    "python_programming": 15,
    "data_preprocessing": 10,
    "ml_algorithms": 15,
    "model_training_testing": 15,
    "mini_project_development": 20,
    "presentation_communication": 10,
    "attendance_participation": 5
}


def load_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "Student assessment dataset not found!"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = list(CRITERIA.keys())

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    return df


def save_dataset(df):

    os.makedirs("dataset", exist_ok=True)

    df.to_csv(
        DATASET_PATH,
        index=False
    )


def add_student(data):

    df = load_dataset()

    new_student = pd.DataFrame([data])

    updated_df = pd.concat(
        [df, new_student],
        ignore_index=True
    )

    save_dataset(updated_df)

    return updated_df


def get_dataset_statistics(df):

    return {
        "total_students": len(df),
        "average_marks": round(
            df["total_marks"].mean(), 2
        ),
        "highest_marks": df["total_marks"].max(),
        "lowest_marks": df["total_marks"].min(),
        "pass_count": int(
            (df["total_marks"] >= 50).sum()
        ),
        "support_count": int(
            (df["total_marks"] < 50).sum()
        )
    }

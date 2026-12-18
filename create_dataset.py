
import pandas as pd
import numpy as np
import os

# Reproducible sample data
np.random.seed(42)

# Number of students
number_of_students = 500

# Evaluation criteria and maximum marks
criteria = {
    "ai_ml_fundamentals": 10,
    "python_programming": 15,
    "data_preprocessing": 10,
    "ml_algorithms": 15,
    "model_training_testing": 15,
    "mini_project_development": 20,
    "presentation_communication": 10,
    "attendance_participation": 5
}

# Create dataset
data = {}

data["student_id"] = [
    f"STU{i:03d}"
    for i in range(1, number_of_students + 1)
]

# Generate marks for every criterion
for column, maximum in criteria.items():

    marks = np.random.beta(
        5, 2,
        size=number_of_students
    ) * maximum

    data[column] = np.round(marks).astype(int)

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Calculate total marks
criterion_columns = list(criteria.keys())

df["total_marks"] = df[criterion_columns].sum(axis=1)

# Assign grades
def calculate_grade(total):

    if total >= 90:
        return "A+"

    elif total >= 80:
        return "A"

    elif total >= 70:
        return "B"

    elif total >= 60:
        return "C"

    elif total >= 50:
        return "D"

    else:
        return "F"

# Assign performance levels
def calculate_performance(total):

    if total >= 90:
        return "Excellent"

    elif total >= 80:
        return "Very Good"

    elif total >= 70:
        return "Good"

    elif total >= 60:
        return "Average"

    elif total >= 50:
        return "Needs Improvement"

    else:
        return "Requires Training"

df["grade"] = df["total_marks"].apply(
    calculate_grade
)

df["performance_level"] = df["total_marks"].apply(
    calculate_performance
)

# Mark these records as synthetic
df["data_type"] = "Synthetic"

# Create dataset directory
os.makedirs("dataset", exist_ok=True)

# Save CSV
df.to_csv(
    "dataset/student_assessments.csv",
    index=False
)

print("Dataset created successfully!")
print("Total Students:", len(df))
print("Total Columns:", len(df.columns))

print("\nDataset Preview:")
print(df.head())

print("\nPerformance Distribution:")
print(df["performance_level"].value_counts())
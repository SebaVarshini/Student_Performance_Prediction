
import os
import joblib
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from database import CRITERIA


MODEL_PATH = "models/skill_cluster_model.pkl"

FEATURES = list(CRITERIA.keys())


# --------------------------------
# PERFORMANCE EVALUATION
# --------------------------------

def calculate_performance(marks):

    total = sum(marks.values())

    if total >= 90:
        grade = "A+"
        performance = "Excellent"

    elif total >= 80:
        grade = "A"
        performance = "Very Good"

    elif total >= 70:
        grade = "B"
        performance = "Good"

    elif total >= 60:
        grade = "C"
        performance = "Average"

    elif total >= 50:
        grade = "D"
        performance = "Needs Improvement"

    else:
        grade = "F"
        performance = "Requires Training"

    return total, grade, performance


# --------------------------------
# TRAIN KMEANS MODEL
# --------------------------------

def train_cluster_model(df):

    X = df[FEATURES].copy()

    # Scale the features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Train KMeans
    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    # Save model and scaler
    os.makedirs("models", exist_ok=True)

    joblib.dump(
        {
            "model": kmeans,
            "scaler": scaler,
            "features": FEATURES
        },
        MODEL_PATH
    )

    return kmeans, scaler


# --------------------------------
# LOAD SAVED MODEL
# --------------------------------

def load_cluster_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


# --------------------------------
# PREDICT STUDENT CLUSTER
# --------------------------------

def predict_student_cluster(marks, cluster_data):

    model = cluster_data["model"]
    scaler = cluster_data["scaler"]

    input_df = pd.DataFrame(
        [marks],
        columns=FEATURES
    )

    scaled_input = scaler.transform(input_df)

    cluster = model.predict(scaled_input)[0]

    return int(cluster)


# --------------------------------
# ADD CLUSTER LABELS TO DATASET
# --------------------------------

def get_clustered_data(df, cluster_data):

    X = df[FEATURES]

    scaled_data = cluster_data["scaler"].transform(X)

    result = df.copy()

    result["Skill Cluster"] = (
        cluster_data["model"].predict(scaled_data)
    )

    return result

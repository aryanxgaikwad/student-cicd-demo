import joblib
import pandas as pd
import os
import subprocess

def test_model_file_exists():
    # Train first if model doesn't exist (for CI environment)
    if not os.path.exists("model.pkl"):
        subprocess.run(["python", "train.py"], check=True)
    assert os.path.exists("model.pkl")

def test_model_predicts_valid_output():
    if not os.path.exists("model.pkl"):
        subprocess.run(["python", "train.py"], check=True)
    model = joblib.load("model.pkl")

    sample = pd.DataFrame([{
        "CGPA": 8.0,
        "Attendance": 85,
        "CodingScore": 78,
        "Projects": 3,
        "Internship": 1
    }])

    prediction = model.predict(sample)[0]
    assert prediction in [0, 1]
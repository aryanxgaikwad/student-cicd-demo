import joblib
import pandas as pd

# Load the trained model
model = joblib.load("model.pkl")

# Example new student data
new_student = pd.DataFrame([{
    "CGPA": 8.2,
    "Attendance": 90,
    "CodingScore": 82,
    "Projects": 3,
    "Internship": 1
}])

prediction = model.predict(new_student)[0]
result = "Placed" if prediction == 1 else "Not Placed"

print(f"Prediction for new student: {result}")
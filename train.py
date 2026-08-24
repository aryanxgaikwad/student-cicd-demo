import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Load data
df = pd.read_csv("data/student_placement.csv")

X = df[["CGPA", "Attendance", "CodingScore", "Projects", "Internship"]]
y = df["Placement"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model selection: Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Model trained. Test accuracy: {accuracy:.2f}")

# Save trained model
joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")
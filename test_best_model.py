
import joblib

# Load Saved Model
model = joblib.load("models/enron_best_pipeline.pkl")

# Test Emails
emails = [
    "Congratulations! You have won a free prize. Click here now!",
    "Hi John, please find the meeting report attached."
]

# Make Predictions
predictions = model.predict(emails)

# Show Results
for email, prediction in zip(emails, predictions):
    print("Email:", email)
    print("Prediction:", prediction)
    print("-------------------------")

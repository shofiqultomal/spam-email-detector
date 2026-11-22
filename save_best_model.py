import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from pathlib import Path
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/enron_cleaned.csv")

x = df["text"]
y = df["label"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.20,random_state=42)
# Pipeline
best_pipeline = Pipeline([
    ("vectorizer",TfidfVectorizer()),
    ("model",LinearSVC())
])
#model train
best_pipeline.fit(x_train,y_train)

#Create model folder##
Path("model").mkdir(exist_ok=True)
# Save Pipeline
joblib.dump(
    best_pipeline,
    "models/enron_best_pipeline.pkl"
)

print("Best Model Saved Successfully!")
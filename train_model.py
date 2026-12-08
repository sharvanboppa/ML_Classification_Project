import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
class WineQualityModel:
    # Constructor
    def __init__(self, dataset_path, model_path):
        self.dataset_path = dataset_path
        self.model_path = model_path
        self.data = None
        self.X = None
        self.y = None
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.columns = [
            "fixed acidity",
            "volatile acidity",
            "citric acid",
            "residual sugar",
            "chlorides",
            "free sulfur dioxide",
            "total sulfur dioxide",
            "density",
            "pH",
            "sulphates",
            "alcohol"
        ]
    # Load dataset
    def load_data(self):
        self.data = pd.read_csv(self.dataset_path)
        print("Dataset loaded successfully!")
        print("Dataset Shape:", self.data.shape)
    # Clean dataset
    def clean_data(self):
        self.data = self.data.drop_duplicates()
        self.data = self.data.dropna()
        print("Data cleaning completed!")
    # Prepare dataset
    def prepare_data(self):
        self.data["quality_label"] = (
            self.data["quality"] >= 6
        ).astype(int)
        self.X = self.data[self.columns]
        self.y = self.data["quality_label"]
        print("Features and target separated!")
    # Split dataset
    def split_data(self):
        self.X_train, self.X_test, self.y_train, self.y_test = (
            train_test_split(
                self.X,
                self.y,
                test_size=0.2,
                random_state=42,
                stratify=self.y
            )
        )
        print("Dataset split completed!")
    # Train model
    def train_model(self):
        self.model = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        )
        self.model.fit(self.X_train, self.y_train)
        print("Model training completed!")
    # Evaluate model
    def evaluate_model(self):
        predictions = self.model.predict(self.X_test)
        accuracy = accuracy_score(
            self.y_test, predictions
        )
        print("\nModel Evaluation")
        print("-----------------------")
        print("Accuracy:", accuracy)
        print("\nClassification Report:")
        print(classification_report(
            self.y_test, predictions
        ))
        print("Confusion Matrix:")
        print(confusion_matrix(
            self.y_test, predictions
        ))
    # Save model
    def save_model(self):
        model_data = {
            "model": self.model,
            "columns": self.columns,
            "class_mapping": {
                0: "Not Good Quality",
                1: "Good Quality"
            },
            "target_rule": "quality >= 6"
        }
        with open(self.model_path, "wb") as file:
            pickle.dump(model_data, file)
        print("Model saved successfully!")
    # Execute complete workflow
    def run(self):
        self.load_data()
        self.clean_data()
        self.prepare_data()
        self.split_data()
        self.train_model()
        self.evaluate_model()
        self.save_model()
# Creating object
if __name__ == "__main__":
    wine_model = WineQualityModel(
        dataset_path="dataset/WineQT.csv",
        model_path="wine_quality_model.pkl"
    )
    wine_model.run()

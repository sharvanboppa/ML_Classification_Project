
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error


class WineQuality:

    def __init__(self):
        try:
            self.data = None
            self.X = None
            self.y = None
            self.X_train = None
            self.X_test = None
            self.y_train = None
            self.y_test = None
            self.model = None

            self.model_path = "wine_quality_model.pkl"

        except Exception as e:
            print("Initialization Error:", e)

    def load_data(self):
        try:
            self.data = pd.read_csv("dataset/WineQT.csv")

            print("Dataset Loaded Successfully!")
            print("Dataset Shape:", self.data.shape)

            if "Id" in self.data.columns:
                self.data.drop("Id", axis=1, inplace=True)

            print("Id Column Removed Successfully!")

            self.X = self.data.drop("quality", axis=1)
            self.y = self.data["quality"]

            print("Independent Features:", self.X.columns.tolist())
            print("Target Variable: quality")

        except Exception as e:
            print("Data Loading Error:", e)
            raise

    def split_data(self):
        try:
            self.X_train, self.X_test, self.y_train, self.y_test = (
                train_test_split(
                    self.X,
                    self.y,
                    test_size=0.2,
                    random_state=42,
                    stratify=self.y
                )
            )

            print("Training and Testing Data Split Successfully!")

        except Exception as e:
            print("Data Splitting Error:", e)
            raise

    def train_model(self):
        try:
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

            self.model.fit(self.X_train, self.y_train)

            print("Model Training Completed Successfully!")

        except Exception as e:
            print("Model Training Error:", e)
            raise

    def evaluate_model(self):
        try:
            predictions = self.model.predict(self.X_test)

            accuracy = accuracy_score(
                self.y_test,
                predictions
            )

            mse = mean_squared_error(
                self.y_test,
                predictions
            )

            rmse = np.sqrt(mse)

            print("\n----- Model Evaluation -----")
            print("Accuracy:", accuracy)
            print("Accuracy Percentage:", accuracy * 100, "%")
            print("Mean Squared Error:", mse)
            print("Root Mean Squared Error:", rmse)

            return {
                "accuracy": float(accuracy),
                "mse": float(mse),
                "rmse": float(rmse)
            }

        except Exception as e:
            print("Model Evaluation Error:", e)
            raise

    def save_model(self, metrics):
        try:
            saved_data = {
                "model": self.model,
                "features": self.X.columns.tolist(),
                "metrics": metrics
            }

            with open(self.model_path, "wb") as file:
                pickle.dump(saved_data, file)

            print("\nModel Saved Successfully!")
            print("File:", self.model_path)

        except Exception as e:
            print("Model Saving Error:", e)
            raise

    def load_model(self):
        try:
            with open(self.model_path, "rb") as file:
                saved_data = pickle.load(file)

            print("Saved Model Loaded Successfully!")

            return saved_data

        except Exception as e:
            print("Model Loading Error:", e)
            raise

    def predict_quality(self, input_data):
        try:
            prediction = self.model.predict(input_data)

            return prediction

        except Exception as e:
            print("Prediction Error:", e)
            raise

    def main(self):
        try:
            self.load_data()
            self.split_data()
            self.train_model()

            metrics = self.evaluate_model()

            self.save_model(metrics)

            print("\nProject Execution Completed Successfully!")

        except Exception as e:
            print("Main Execution Error:", e)


if __name__ == "__main__":
    try:
        wine = WineQuality()
        wine.main()

    except Exception as e:
        print("Program Execution Error:", e)

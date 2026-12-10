
import sys
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    mean_squared_error,
    root_mean_squared_error
)


class WINE:

    def __init__(self, path):

        try:
            self.path = path
            self.df = None

            self.X = None
            self.Y = None

            self.X_train = None
            self.X_test = None
            self.Y_train = None
            self.Y_test = None

            self.best_k = None
            self.model = None
            self.metrics = {}

            self.model_path = "wine_quality_model.pkl"

            self.load_data()

        except Exception as e:
            print("Initialization Error:", e)
            raise

    # Load dataset
    def load_data(self):

        try:
            self.df = pd.read_csv(self.path)

            # Remove Id column if present
            self.df = self.df.drop(
                columns=["Id"],
                errors="ignore"
            )

            # Separate input and output
            self.X = self.df.drop(columns=["quality"])
            self.Y = self.df["quality"]

            print("Dataset loaded successfully!")
            print("Dataset shape:", self.df.shape)
            print("Input features:", list(self.X.columns))

        except Exception as e:
            print("Data Loading Error:", e)
            raise

    # Split dataset
    def splitting(self):

        try:
            self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(
                self.X,
                self.Y,
                test_size=0.2,
                random_state=42,
                stratify=self.Y
            )

            print("\nTraining data:", self.X_train.shape)
            print("Testing data:", self.X_test.shape)

        except Exception as e:
            print("Data Splitting Error:", e)
            raise

    # Find the best K value
    def best_k_value(self):

        try:
            # Split training data again for validation
            X_train, X_valid, Y_train, Y_valid = train_test_split(
                self.X_train,
                self.Y_train,
                test_size=0.2,
                random_state=42,
                stratify=self.Y_train
            )

            best_accuracy = 0
            best_k = 1

            # Try K values from 1 to 30
            max_k = min(30, len(X_train))

            print("\nFinding the best K value...\n")

            for k in range(1, max_k + 1):

                model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=k))
                ])

                model.fit(X_train, Y_train)

                prediction = model.predict(X_valid)

                accuracy = accuracy_score(Y_valid, prediction)

                print(f"K = {k}, Validation Accuracy = {accuracy:.4f}")

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_k = k

            self.best_k = best_k

            print("\nBest K value:", self.best_k)
            print("Best Validation Accuracy:", round(best_accuracy, 4))

        except Exception as e:
            print("Best K Selection Error:", e)
            raise

    # Train final model using best K
    def training(self):

        try:
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=self.best_k))
            ])

            self.model.fit(self.X_train, self.Y_train)

            self.train_prediction = self.model.predict(self.X_train)

            print("\nTraining Confusion Matrix:")
            print(confusion_matrix(self.Y_train, self.train_prediction))

            print("\nTraining Accuracy:")
            print(accuracy_score(self.Y_train, self.train_prediction))

            print("\nTraining Classification Report:")
            print(
                classification_report(
                    self.Y_train,
                    self.train_prediction,
                    zero_division=0
                )
            )

            print("\nModel training completed!")

        except Exception as e:
            print("Training Error:", e)
            raise

    # Test model
    def testing(self):

        try:
            self.test_prediction = self.model.predict(self.X_test)

            accuracy = accuracy_score(
                self.Y_test,
                self.test_prediction
            )

            mse = mean_squared_error(
                self.Y_test,
                self.test_prediction
            )

            rmse = np.sqrt(mse)

            self.metrics = {
                "best_k": int(self.best_k),
                "test_accuracy": float(accuracy),
                "mse": float(mse),
                "rmse": float(rmse)
            }

            print("\nTesting Confusion Matrix:")
            print(confusion_matrix(self.Y_test, self.test_prediction))

            print("\nTesting Accuracy:")
            print(accuracy)

            print("\nTesting Classification Report:")
            print(
                classification_report(
                    self.Y_test,
                    self.test_prediction,
                    zero_division=0
                )
            )

            print("\nMSE:", mse)
            print("RMSE:", rmse)

            print("\nModel testing completed!")

        except Exception as e:
            print("Testing Error:", e)
            raise

    # Save trained model
    def save(self):

        try:
            saved_data = {
                "model": self.model,
                "features": self.X.columns.tolist(),
                "metrics": self.metrics,
                "best_k": self.best_k
            }

            with open(self.model_path, "wb") as file:
                pickle.dump(saved_data, file)

            print("\nModel saved successfully!")

        except Exception as e:
            print("Model Saving Error:", e)
            raise

    # Load saved model
    def load_saved_model(self):

        try:
            with open(self.model_path, "rb") as file:
                saved_data = pickle.load(file)

            print("Saved model loaded successfully!")
            return saved_data

        except Exception as e:
            print("Model Loading Error:", e)
            raise

    # Run complete program
    def main(self):

        try:
            self.splitting()
            self.best_k_value()
            self.training()
            self.testing()
            self.save()

            print("\nAll operations completed successfully!")

        except Exception as e:
            print("Main Program Error:", e)
            raise


# Main Program
if __name__ == "__main__":

    try:
        obj = WINE("dataset/WineQT.csv")
        obj.main()

    except Exception as e:
        print("Program Failed:", e)

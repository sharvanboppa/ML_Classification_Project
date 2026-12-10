
import os
import pickle
import pandas as pd

from flask import Flask, render_template, request


class WineQualityWebApp:

    def __init__(self):

        try:
            self.app = Flask(__name__)

            base_path = os.path.dirname(os.path.abspath(__file__))

            self.model_path = os.path.join(
                base_path,
                "wine_quality_model.pkl"
            )

            self.model = None
            self.features = []
            self.metrics = {}
            self.best_k = None

            self.load_model()
            self.create_routes()

        except Exception as e:
            print("Application Initialization Error:", e)
            raise

    # Load saved KNN model
    def load_model(self):

        try:
            with open(self.model_path, "rb") as file:
                saved_data = pickle.load(file)

            self.model = saved_data["model"]
            self.features = saved_data["features"]
            self.metrics = saved_data["metrics"]
            self.best_k = saved_data["best_k"]

            print("KNN model loaded successfully!")
            print("Best K:", self.best_k)

        except Exception as e:
            print("Model Loading Error:", e)
            raise

    # Create website routes
    def create_routes(self):

        try:

            @self.app.route("/")
            def home():

                return render_template(
                    "index.html",
                    features=self.features,
                    metrics=self.metrics,
                    prediction=None,
                    error=None
                )

            @self.app.route("/predict", methods=["POST"])
            def predict():

                try:
                    input_values = []

                    for feature in self.features:

                        value = request.form.get(feature, "").strip()

                        if not value:
                            raise ValueError(
                                f"Please enter a value for {feature}."
                            )

                        input_values.append(float(value))

                    input_data = pd.DataFrame(
                        [input_values],
                        columns=self.features
                    )

                    prediction = self.model.predict(input_data)[0]

                    return render_template(
                        "index.html",
                        features=self.features,
                        metrics=self.metrics,
                        prediction=prediction,
                        error=None
                    )

                except (ValueError, TypeError) as e:

                    return render_template(
                        "index.html",
                        features=self.features,
                        metrics=self.metrics,
                        prediction=None,
                        error=str(e)
                    )

                except Exception as e:

                    return render_template(
                        "index.html",
                        features=self.features,
                        metrics=self.metrics,
                        prediction=None,
                        error=f"Prediction Error: {str(e)}"
                    )

        except Exception as e:
            print("Route Creation Error:", e)
            raise


# Create Flask application for Gunicorn
web_app = WineQualityWebApp()
app = web_app.app


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )

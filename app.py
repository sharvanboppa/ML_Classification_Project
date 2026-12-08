
import os
import pickle
import pandas as pd

from flask import Flask, render_template, request


class WineQualityWebApp:

    def __init__(self):
        try:
            self.app = Flask(__name__)

            base_path = os.path.dirname(
                os.path.abspath(__file__)
            )

            self.model_path = os.path.join(
                base_path,
                "wine_quality_model.pkl"
            )

            self.model = None
            self.feature_names = []
            self.metrics = {}

            self.load_model()
            self.create_routes()

        except Exception as e:
            print("Initialization Error:", e)
            raise

    def load_model(self):
        try:
            with open(self.model_path, "rb") as file:
                saved_data = pickle.load(file)

            if isinstance(saved_data, dict):
                self.model = saved_data["model"]
                self.feature_names = saved_data["features"]
                self.metrics = saved_data.get("metrics", {})

            else:
                self.model = saved_data

            print("Model Loaded Successfully!")
            print("Features:", self.feature_names)

        except Exception as e:
            print("Model Loading Error:", e)
            raise

    def create_routes(self):
        try:

            @self.app.route("/")
            def home():
                try:
                    return render_template(
                        "index.html",
                        features=self.feature_names,
                        metrics=self.metrics
                    )

                except Exception as e:
                    print("Home Page Error:", e)
                    return "Unable to load home page.", 500

            @self.app.route("/predict", methods=["POST"])
            def predict():
                try:
                    input_values = []

                    for feature in self.feature_names:
                        value = float(request.form[feature])
                        input_values.append(value)

                    input_data = pd.DataFrame(
                        [input_values],
                        columns=self.feature_names
                    )

                    prediction = self.model.predict(input_data)

                    return render_template(
                        "index.html",
                        features=self.feature_names,
                        metrics=self.metrics,
                        prediction=int(prediction[0])
                    )

                except Exception as e:
                    print("Prediction Error:", e)

                    return render_template(
                        "index.html",
                        features=self.feature_names,
                        metrics=self.metrics,
                        error=str(e)
                    ), 400

        except Exception as e:
            print("Route Creation Error:", e)
            raise


try:
    web_app = WineQualityWebApp()
    app = web_app.app

except Exception as e:
    print("Flask Application Error:", e)
    raise


if __name__ == "__main__":
    try:
        port = int(os.environ.get("PORT", 5000))

        app.run(
            host="0.0.0.0",
            port=port,
            debug=False
        )

    except Exception as e:
        print("Application Running Error:", e)


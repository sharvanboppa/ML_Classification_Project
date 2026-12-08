from flask import Flask, render_template, request
import pickle
import numpy as np
class WineQualityApp:
    # Constructor
    def __init__(self, model_path):
        self.app = Flask(__name__)
        self.model_path = model_path
        self.model = None
        self.columns = []
        self.class_mapping = {}
        self.load_model()
        self.configure_routes()
    # Load trained model
    def load_model(self):
        try:
            with open(self.model_path, "rb") as file:
                model_data = pickle.load(file)
            self.model = model_data["model"]
            self.columns = model_data["columns"]
            self.class_mapping = model_data["class_mapping"]
            print("Model loaded successfully!")
        except FileNotFoundError:
            print("Error: Model file not found!")
            raise
        except Exception as error:
            print("Error loading model:", error)
            raise
    # Home page route
    def home(self):
        return render_template(
            "index.html",
            columns=self.columns
        )
    # Prediction route
    def predict(self):
        try:
            input_values = []
            for column in self.columns:
                value = request.form.get(column)
                if value is None or value.strip() == "":
                    raise ValueError(
                        f"Please enter a value for {column}"
                    )
                input_values.append(float(value))
            input_data = np.array(
                input_values
            ).reshape(1, -1)
            # Make prediction
            prediction = self.model.predict(input_data)[0]
            # Get prediction probability
            probabilities = self.model.predict_proba(input_data)[0]
            confidence = probabilities[int(prediction)] * 100
            result = self.class_mapping[int(prediction)]
            return render_template(
                "index.html",
                columns=self.columns,
                prediction=result,
                confidence=round(confidence, 2),
                input_values=request.form
            )
        except ValueError as error:
            return render_template(
                "index.html",
                columns=self.columns,
                error=str(error),
                input_values=request.form
            )
        except Exception as error:
            return render_template(
                "index.html",
                columns=self.columns,
                error=f"Prediction error: {error}",
                input_values=request.form
            )
    # Configure Flask routes
    def configure_routes(self):
        self.app.add_url_rule(
            "/",
            view_func=self.home,
            methods=["GET"]
        )
        self.app.add_url_rule(
            "/predict",
            view_func=self.predict,
            methods=["POST"]
        )
    # Run Flask application
    def run(self):
        self.app.run(
            host="127.0.0.1",
            port=5000,
            debug=True
        )
# Creating object
if __name__ == "__main__":
    wine_app = WineQualityApp(
        model_path="wine_quality_model.pkl"
    )
    wine_app.run()

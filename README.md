# Wine Quality Classification 🍷

## Project Overview

The Wine Quality Classification project is a Machine Learning application that predicts wine quality based on its physicochemical properties.

The model uses the Wine Quality dataset and a Random Forest Classifier to classify wine quality from 11 input features.

The project also includes a Flask-based web application that allows users to enter wine properties and get a predicted quality.

## Objectives

- Load and preprocess the Wine Quality dataset.
- Remove unnecessary columns such as `Id`.
- Identify independent and dependent variables.
- Split the dataset into training and testing sets.
- Train a Random Forest Classification model.
- Evaluate the model using Accuracy, Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).
- Save and load the trained model using Pickle.
- Build a web application using Flask.
- Deploy the application using Render.

## Technologies Used

- **Programming Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn
- **Machine Learning Algorithm:** Random Forest Classifier
- **Web Framework:** Flask
- **Frontend:** HTML, CSS
- **Model Serialization:** Pickle
- **Deployment:** Render
- **Version Control:** Git and GitHub

## Dataset

The project uses the Wine Quality dataset (`WineQT.csv`).

The dataset contains physicochemical properties of wine samples.

### Input Features

1. Fixed Acidity
2. Volatile Acidity
3. Citric Acid
4. Residual Sugar
5. Chlorides
6. Free Sulfur Dioxide
7. Total Sulfur Dioxide
8. Density
9. pH
10. Sulphates
11. Alcohol

**Target Variable:** `quality`

The `Id` column is removed during preprocessing.

## Project Structure

```text
ML_Classification_Project/
│
├── dataset/
│   └── WineQT.csv
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── main.py
├── app.py
├── requirements.txt
├── Procfile
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sharvanboppa/ML_Classification_Project.git
```

### 2. Navigate to the Project Directory

```bash
cd ML_Classification_Project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

## Model Training

Run the following command to preprocess the dataset, train the model, evaluate its performance, and save the trained model.

```bash
python main.py
```

The trained model is saved as a Pickle file:

```text
wine_quality_model.pkl
```

## Run the Flask Web Application

After training the model, start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

Enter the wine properties in the form and click the Predict button to view the predicted wine quality.

## Model Evaluation

The model performance is evaluated using:

- **Accuracy Score:** Measures the percentage of correctly classified predictions.
- **Mean Squared Error (MSE):** Measures the average squared difference between actual and predicted values.
- **Root Mean Squared Error (RMSE):** Represents the square root of MSE.

## Machine Learning Algorithm

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting.

It is used in this project to predict wine quality based on its chemical properties.

## Deployment

The Flask web application can be deployed on Render.

1. Push the project to GitHub.
2. Sign in to Render.
3. Create a new Web Service.
4. Connect the GitHub repository.
5. Configure the following commands:

**Build Command:**

```bash
pip install -r requirements.txt && python main.py
```

**Start Command:**

```bash
gunicorn app:app
```

6. Deploy the application and access it using the generated Render URL.

## Author

**Sharvan Boppa**

- GitHub: [sharvanboppa](https://github.com/sharvanboppa)
- LinkedIn: [Sharvan Boppa](https://linkedin.com/in/sharvan-boppa)

---

⭐ If you find this project useful, feel free to explore the repository!

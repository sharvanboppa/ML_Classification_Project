# 🍷 Wine Quality Classification using KNN

## 📌 Project Overview

This project predicts wine quality based on its physicochemical properties using a Machine Learning classification algorithm called **K-Nearest Neighbors (KNN)**.

The project includes a Best K Selection process that tests different values of K and selects the value with the highest validation accuracy.

A Flask-based web application allows users to enter wine properties and receive a predicted wine quality.

## 🎯 Project Objectives

- Load and process the Wine Quality dataset.
- Remove unnecessary columns such as `Id`.
- Separate independent and dependent variables.
- Split the dataset into training and testing sets.
- Apply feature scaling using StandardScaler.
- Find the best K value using a loop.
- Train a KNN classification model.
- Evaluate the model using classification metrics.
- Save and load the trained model using Pickle.
- Develop a web application using Flask.
- Deploy the application using Render.

## 📂 Project Structure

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
├── .python-version
├── .gitignore
└── README.md
```

## 📊 Dataset Information

**Dataset:** Wine Quality Dataset (WineQT.csv)

The dataset contains physicochemical properties of wine and its quality score.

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

**Target Variable:** Quality

The `Id` column is removed during data preprocessing.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS
- Pickle
- Git and GitHub
- Render

## 🤖 Machine Learning Algorithm

### K-Nearest Neighbors (KNN)

KNN is a supervised Machine Learning algorithm used for classification.

It predicts the class of a new data point based on the classes of its nearest neighboring data points.

### Best K Selection

The project uses a loop to test K values from 1 to 30.

- Train a KNN model for each K value.
- Predict validation data.
- Calculate validation accuracy.
- Compare the accuracy values.
- Select the K value with the highest validation accuracy.

The selected K value is used to train the final model.

### Feature Scaling

StandardScaler is applied before KNN because the algorithm uses distances to identify neighboring data points.

A Scikit-learn Pipeline combines feature scaling and KNN classification.

## 📈 Model Evaluation

The model is evaluated using:

- Confusion Matrix
- Accuracy Score
- Classification Report
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

The test dataset is kept separate during best K selection and used for final evaluation.

## 💾 Model Saving and Loading

The trained model is saved using Python Pickle.

**Model file:** `wine_quality_model.pkl`

The saved file contains:

- Trained KNN model and scaler
- Input feature names
- Model evaluation metrics
- Selected best K value

## 🌐 Web Application

The Flask web application provides an interface where users can:

1. Enter the 11 wine physicochemical properties.
2. Submit the input values.
3. Receive the predicted wine quality.
4. View the best K value and model evaluation metrics.

## ⚙️ Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/sharvanboppa/ML_Classification_Project.git
```

### 2. Navigate to the Project Folder

```bash
cd ML_Classification_Project
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Train the Model

```bash
python main.py
```

This executes data preprocessing, best K selection, model training, evaluation and model saving.

### 7. Run the Flask Application

```bash
python app.py
```

### 8. Open the Website

Visit:

```text
http://127.0.0.1:5000
```

## 🚀 Deployment

The application is deployed using Render.

**Build Command:**

```bash
pip install -r requirements.txt && python main.py
```

**Start Command:**

```bash
gunicorn app:app
```

The model is generated during the Render build process before the Flask application starts.

## 📌 Key Features

- Automated Best K Selection
- KNN Classification
- Feature Scaling
- Model Evaluation
- Pickle Model Persistence
- Flask Web Interface
- Responsive HTML and CSS Design
- GitHub Version Control
- Render Deployment

## 👨‍💻 Author

**Sharvan Boppa**

GitHub: https://github.com/sharvanboppa

LinkedIn: https://www.linkedin.com/in/sharvanboppa/

---

⭐ If you find this project useful, feel free to explore the repository.

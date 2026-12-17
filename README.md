# 🛍️ ShopSmart – E-Commerce Purchase Prediction
ShopSmart is a machine learning project that predicts customer purchase behavior using e-commerce session data. Built with Python, Scikit-learn, Decision Tree Classifier, GridSearchCV and Streamlit, featuring model evaluation, individual predictions and batch predictions.

## 📌 Project Overview

ShopSmart is a Machine Learning project that predicts whether a website visitor is likely to make a purchase based on their browsing session information.

The project uses a **Decision Tree Classifier** to analyze visitor behavior and classify sessions into two categories:

- **Purchase (Revenue = True)**
- **No Purchase (Revenue = False)**

A Streamlit web application provides an interactive interface for making individual and batch predictions.

## 🎯 Project Objectives

- Predict customer purchase behavior using browsing session data.
- Handle the imbalanced nature of the dataset.
- Train and optimize a Decision Tree Classification model.
- Evaluate model performance using the F1 Score.
- Provide an interactive interface for real-time predictions.

## 📂 Dataset Information

The project uses the `shop_smart_ecommerce.csv` dataset.

**Dataset details:**
- Total records: 12,330
- Total original features: 18
- Target variable: `Revenue`
- Target type: Binary classification

The dataset contains information about:
- Administrative page visits
- Informational page visits
- Product-related page visits
- Page visit duration
- Bounce Rates and Exit Rates
- Page Values
- Operating Systems and Browsers
- Traffic Type and Visitor Region
- Month, Weekend and Visitor Type

## 🛠️ Technologies Used

- Python
- Pandas – Data manipulation
- NumPy – Numerical operations
- Scikit-learn – Machine Learning
- Matplotlib – Data visualization
- Streamlit – Web application

## ⚙️ Machine Learning Workflow

1. **Data Loading:** Import the e-commerce dataset.
2. **Data Preprocessing:** Handle categorical and numerical features.
3. **Feature Encoding:** Apply One-Hot Encoding to categorical features.
4. **Train-Test Split:** Split the dataset into 80% training and 20% testing data using stratification.
5. **Model Building:** Train a Decision Tree Classifier.
6. **Hyperparameter Tuning:** Use GridSearchCV with 5-fold stratified cross-validation.
7. **Model Evaluation:** Evaluate using F1 Score, Precision, Recall, Accuracy and Confusion Matrix.
8. **Prediction:** Predict customer purchase behavior through the Streamlit application.

## 🤖 Model Details

**Algorithm:** Decision Tree Classifier

**Hyperparameter Tuning:** GridSearchCV

Parameters tested:

- `max_depth`: 4, 6, 8
- `min_samples_leaf`: 20, 30, 50

**Cross-validation:** 5-Fold Stratified Cross-Validation

**Evaluation Metric:** F1 Score

**Target Benchmark:** 0.55

## 🚀 Streamlit Application Features

- Model performance dashboard
- F1 Score, Accuracy, Precision and Recall
- Confusion Matrix visualization
- Classification Report
- Individual customer purchase prediction
- Batch prediction through CSV upload
- Download predictions as a CSV file
- Training dataset preview and target distribution

The application trains the model directly from the supplied dataset. No pre-trained `.pkl` file is required.

## 📁 Project Structure

```text
ShopSmart/
│
├── app.py
├── shop_smart_ecommerce.csv
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/ShopSmart.git
```

### 2. Navigate to the Project Folder

```bash
cd ShopSmart
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

The project dependencies are:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
```

## 📊 Model Evaluation

The model is evaluated on a separate test dataset using:

- F1 Score
- Precision
- Recall
- Accuracy
- Confusion Matrix
- Classification Report

The project uses F1 Score as its primary evaluation metric because the dataset has an imbalanced target variable.

## 🔮 Future Improvements

- Experiment with additional classification algorithms.
- Improve model performance through feature engineering.
- Add more interactive data visualizations.
- Deploy the application online.

## 👨‍💻 Author

**Keshav Kumar**

B.Tech – Computer Science and Engineering (Data Science)

## 📄 License

This project is developed for educational and learning purposes.

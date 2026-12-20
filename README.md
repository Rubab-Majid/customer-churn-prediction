# Customer Churn Prediction & Retention Analysis

This is a Data Science project I built to understand customer churn and explore how machine learning can help identify customers who may leave a service.

I used a Telco Customer Churn dataset for this project. I started by understanding the data, then cleaned it, explored different patterns, and trained machine learning models. I also created a Streamlit dashboard to make the analysis and predictions easier to explore.

## Project Overview

Customer churn means customers stop using a company's services. Understanding why customers leave can help businesses improve their services and work on customer retention.

The main purpose of this project is to:
- Explore customer data and identify patterns related to churn.
- Understand which customer groups have higher churn rates.
- Train machine learning models to predict customer churn.
- Build an interactive dashboard to explore the results and test predictions.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## Project Structure


## Project Structure

```text
customer_churn_prediction/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── customer-churn.csv
│   └── customer-churn-cleaned.csv
│
├── models/
│   └── churn-model.pkl
│
├── notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   └── 04_model_training.ipynb
│
├── screenshots/
│   ├── overview_01.png
│   ├── overview_02.png
│   ├── overview_03.png
│   ├── churn-analysis_01.png
│   ├── churn-analysis_02.png
│   ├── churn-analysis_03.png
│   ├── churn-analysis_04.png
│   ├── churn-analysis_05.png
│   ├── churn-analysis_06.png
│   ├── model-insights_01.png
│   ├── model-insights_02.png
│   ├── model-insights_03.png
│   ├── model-insights_04.png
│   ├── prediction_01.png
│   ├── prediction_02.png
│   ├── prediction_03.png
│   └── prediction_04.png
│
├── .gitignore
├── README.md
└── requirements.txt
```


## Project Workflow

### 1. Data Understanding
I explored the dataset to understand its structure, columns, data types, missing values, and customer churn distribution.

### 2. Data Cleaning
I checked for missing and duplicate values, converted the `TotalCharges` column into numeric format, and handled the blank values found in the dataset.

### 3. Exploratory Data Analysis
I explored the relationship between customer churn and different factors, including:
- Contract type
- Payment method
- Customer tenure
- Monthly charges
- Internet services
- Additional services

I used visualizations to make these patterns easier to understand.

### 4. Model Training
I trained and compared three classification algorithms:
- Logistic Regression
- Decision Tree
- Random Forest

I used cross-validation to compare their performance and selected the model based on its F1 score. The selected model was then evaluated on a separate test dataset.

### 5. Dashboard
I created a Streamlit dashboard with four sections:

- **Overview:** General information and customer churn statistics.
- **Churn Analysis:** Visualizations showing patterns related to customer churn.
- **Predict Customer Churn:** Enter customer details to get a churn prediction.
- **Model Insights:** Explore the trained model's important features.


## Dashboard Screenshots

### Overview
![Overview](screenshots/overview_01.png)

![Churn Distribution](screenshots/overview_02.png)

### Churn Analysis
![Churn by Contract](screenshots/churn-analysis_01.png)

![Churn by Payment Method](screenshots/churn-analysis_02.png)

![Customer Tenure Distribution](screenshots/churn-analysis_03.png)

![Churn by Technical Support](screenshots/churn-analysis_05.png)

![Business Interpretation](screenshots/churn-analysis_06.png)

### Model Insights
![Selected Model](screenshots/model-insights_01.png)

![Feature Importance](screenshots/model-insights_02.png)

### Customer Churn Prediction
![Customer Information](screenshots/prediction_01.png)

![Internet Services and Threshold](screenshots/prediction_03.png)

![Prediction Result](screenshots/prediction_04.png)


## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Rubab-Majid/customer-churn-prediction.git
```

### 2. Open the project folder

```bash
cd customer-churn-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install the required libraries

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## What I Learned

While working on this project, I got practical experience with data understanding, data cleaning, exploratory data analysis, feature preprocessing, classification models, model evaluation, and building a dashboard using Streamlit.

## Future Improvements

- Improve model performance through further experimentation.
- Explore additional customer behavior patterns.
- Add more insights and features to the dashboard.

---

This project is part of my learning journey in Data Science.
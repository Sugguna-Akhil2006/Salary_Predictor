# Employee Salary Prediction

A Machine Learning project that predicts employee salaries using Linear Regression based on factors such as age, gender, education level, job title, and years of experience.

## Features

- Data preprocessing and cleaning
- Handling missing values
- Categorical feature encoding using One-Hot Encoding
- Linear Regression model training
- Salary prediction for new employee data
- Model evaluation using MAE, MSE, and R² Score
- Actual vs Predicted Salary visualization

## Technologies Used

- Python
- Pandas
- Scikit-Learn
- Matplotlib

## Dataset Features

- Age
- Gender
- Education Level
- Job Title
- Years of Experience
- Salary

## Model Workflow

1. Load dataset
2. Remove missing values
3. Encode categorical features
4. Split data into training and testing sets
5. Train Linear Regression model
6. Evaluate model performance
7. Predict salaries for new employee data

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## Sample Prediction

Input:

Age: 25
Gender: Male
Education Level: Master's
Job Title: Data Scientist
Years of Experience: 3

Output:

Predicted Salary: ₹XX,XXX

## Installation

```bash
git clone https://github.com/your-username/employee-salary-prediction.git
cd employee-salary-prediction
pip install -r requirements.txt

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv(r"E:\Generative-AI\Machine_Learning\Supervised_projects\Salary Data.csv")

df = df.dropna()

df = pd.get_dummies(
    df,
    columns=['Gender', 'Education Level', 'Job Title'],
    drop_first=True
)

x = df.drop("Salary", axis=1)
y = df["Salary"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


age = float(input("Enter Age: "))
experience = float(input("Enter Years of Experience: "))
gender = input("Enter Gender (Male/Female): ")
education = input("Enter Education Level: ")
job_title = input("Enter Job Title: ")

new_data = pd.DataFrame(0, index=[0], columns=x.columns)
new_data["Age"] = age
new_data["Years of Experience"] = experience

gender_col = f"Gender_{gender}"
education_col = f"Education Level_{education}"
job_col = f"Job Title_{job_title}"

if gender_col in new_data.columns:
    new_data[gender_col] = 1

if education_col in new_data.columns:
    new_data[education_col] = 1

if job_col in new_data.columns:
    new_data[job_col] = 1

salary = model.predict(new_data)

print(f"Predicted Salary: ₹{salary[0]:,.2f}")
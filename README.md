# Ex.No: 6               HOLT WINTERS METHOD
### Date: 

05-12-2026

### AIM:To implement the Holt-Winters method using Python for time series analysis and forecasting future sales values based on historical sales data.

### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions
### PROGRAM:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error

# Step 2: Create sample sales dataset
dates = pd.date_range(
    start='2022-01-01',
    periods=48,
    freq='MS'
)

sales = [
    120, 135, 150, 145, 160, 175,
    180, 190, 200, 210, 220, 250,
    130, 145, 160, 155, 170, 185,
    190, 200, 210, 220, 230, 260,
    140, 155, 170, 165, 180, 195,
    200, 210, 220, 230, 240, 270,
    150, 165, 180, 175, 190, 205,
    210, 220, 230, 240, 250, 280
]

df = pd.DataFrame({
    'date': dates,
    'sales': sales
})

df.to_csv('sales.csv', index=False)

# Step 3: Load dataset
df = pd.read_csv('sales.csv')
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

print("DATASET:")
print(df.head())

# Step 4: Monthly resampling
monthly_sales = df['sales'].resample('MS').sum()

# Step 5: Plot time series
monthly_sales.plot(figsize=(10, 5))
plt.title("Monthly Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# Step 6: Decompose time series
decomposition = seasonal_decompose(
    monthly_sales,
    model='additive',
    period=12
)

decomposition.plot()
plt.show()

# Step 7: Split training and testing data
train = monthly_sales.iloc[:-12]
test = monthly_sales.iloc[-12:]

# Fit Holt-Winters model
model = ExponentialSmoothing(
    train,
    trend='add',
    seasonal='add',
    seasonal_periods=12
)

fit = model.fit()

# TEST PREDICTION
test_prediction = fit.forecast(12)

rmse = np.sqrt(
    mean_squared_error(test, test_prediction)
)

print("\n========== TEST_PREDICTION ==========")
print(test_prediction)
print("\nRMSE:", rmse)

# Plot test prediction
plt.figure(figsize=(10, 5))
plt.plot(test, label='Actual Test Data')
plt.plot(test_prediction, label='Test Prediction')
plt.title("TEST PREDICTION")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()

# Step 8: Mean and standard deviation
mean_value = monthly_sales.mean()
std_value = monthly_sales.std()

print("\nMean:", mean_value)
print("Standard Deviation:", std_value)

# Fit model using complete dataset
final_model = ExponentialSmoothing(
    monthly_sales,
    trend='add',
    seasonal='add',
    seasonal_periods=12
)

final_fit = final_model.fit()

# FINAL PREDICTION
final_prediction = final_fit.forecast(12)

print("\n========== FINAL_PREDICTION ==========")
print(final_prediction)

# Step 9: Plot final prediction
plt.figure(figsize=(10, 5))
plt.plot(monthly_sales, label='Original Sales')
plt.plot(final_prediction, label='Final Prediction')
plt.title("FINAL PREDICTION")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid()
plt.show()
```
### OUTPUT:
<img width="1151" height="750" alt="image" src="https://github.com/user-attachments/assets/8c1a17c8-eac9-4944-92a9-d04f11050e0d" />
<img width="880" height="602" alt="image" src="https://github.com/user-attachments/assets/947cea0d-947c-43a6-80ab-3a0fe65e5b0e" />


TEST_PREDICTION

<img width="521" height="365" alt="image" src="https://github.com/user-attachments/assets/3634f7c6-12e4-4d1f-9a18-18dd18d8cb47" />
<img width="1165" height="621" alt="image" src="https://github.com/user-attachments/assets/ba6966b6-c7bc-4ed5-8a40-7e9d241e46ba" />


FINAL_PREDICTION

<img width="420" height="390" alt="image" src="https://github.com/user-attachments/assets/de41cbef-fddb-483f-ad60-127b9c9e5d26" />
<img width="1087" height="577" alt="image" src="https://github.com/user-attachments/assets/08343555-5b7c-416c-a079-48fffabd02f4" />

### RESULT:
Thus the program run successfully based on the Holt Winters Method model.

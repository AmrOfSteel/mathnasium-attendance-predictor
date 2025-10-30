import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

#Amr Boushaba Mathnasium Analysis Predictor for Mathnasium of Mount Airy!
#We are using Linear Regression for this module as this is a basic start
#Possibly going to predict the attendance using every single seperate day of the week
#For example predict all the Mondays seperate, Tuesdays, etc.

# --- Load & clean the data ---
df = pd.read_csv("efjzeer.csv")
df.columns = ["Date", "Count"]

# Add the current year to fix the 1900 issue
df["Date"] = pd.to_datetime(df["Date"] + "-2025", format="%d-%b-%Y")

# --- Add time-based columns ---
df["Week"] = df["Date"].dt.isocalendar().week
df["Month"] = df["Date"].dt.month_name()
df["DayOfWeek"] = df["Date"].dt.day_name()

# --- Compute weekly averages ---
weekly_avg = df.groupby("Week")["Count"].mean().reset_index()
weekly_avg.columns = ["Week", "Avg_Attendance"]

# --- Linear Regression for forecasting ---
X = weekly_avg["Week"].values.reshape(-1, 1)
y = weekly_avg["Avg_Attendance"].values

model = LinearRegression()
model.fit(X, y)

# Predict next 8 weeks
future_weeks = np.arange(weekly_avg["Week"].max() + 1, weekly_avg["Week"].max() + 9).reshape(-1, 1)
future_preds = model.predict(future_weeks)

# Combine for smooth line plotting
X_all = np.concatenate([X, future_weeks])
y_all = model.predict(X_all)

# --- Plot actual and predicted data ---
plt.figure(figsize=(10,6))

# Actual weekly data
plt.scatter(weekly_avg["Week"], weekly_avg["Avg_Attendance"], color='blue', label="Actual Weekly Avg")

# Moving average for 4 weeks to smooth out the noise
weekly_avg["RollingAvg"] = weekly_avg["Avg_Attendance"].rolling(window=4).mean()
plt.plot(weekly_avg["Week"], weekly_avg["RollingAvg"], color="orange", linewidth=2, label="4 Week Moving Average")
#plt.plot(weekly_avg["Week"], weekly_avg["Avg_Attendance"], color='blue', linewidth=1.5, linestyle='-', alpha=0.7, label="Actual Avg (Connected)")

# Regression line (trend)
plt.plot(X_all, y_all, color='green', linewidth=2, label="Trend Line (Regression)")

# Future predictions
plt.scatter(future_weeks, future_preds, color='red', s=80, label="Predicted (Next 8 Weeks)")

# Annotate predictions with their values
for week, pred in zip(future_weeks.flatten(), future_preds):
    plt.text(week, pred + 0.3, f"{pred:.1f}", color='red', ha='center', fontsize=8)

# Chart styling
plt.title("Weekly Attendance Trend + 8-Week Forecast (Mount Airy 2025)")
plt.xlabel("Week Number")
plt.ylabel("Average Student Attendance")
plt.xticks(range(1, 53, 2))
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --- Summary output ---
print("\nWeekly average attendance (first few weeks):")
print(weekly_avg.head())

print(f"\nOverall yearly average: {df['Count'].mean():.2f} students/day")
print(f"Peak week: {weekly_avg.loc[weekly_avg['Avg_Attendance'].idxmax(), 'Week']}")
print(f"Lowest week: {weekly_avg.loc[weekly_avg['Avg_Attendance'].idxmin(), 'Week']}")

# Show future predictions in a small table
pred_df = pd.DataFrame({
    "Future Week": future_weeks.flatten(),
    "Predicted Attendance": future_preds.round(2)
})
print("\nPredicted attendance for upcoming weeks:")
print(pred_df)
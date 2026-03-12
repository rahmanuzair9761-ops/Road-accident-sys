import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# -------------------------------
# 2. Simulated IoT Sensor Dataset
# -------------------------------
np.random.seed(42)
data_size = 500

speed = np.random.randint(0, 120, data_size)           # km/h
acceleration = np.random.uniform(0, 12, data_size)     # m/s²
tilt = np.random.uniform(0, 90, data_size)             # degrees
impact = np.random.uniform(0, 100, data_size)          # impact force

# Accident condition logic (example rule)
accident = ((impact > 70) & (acceleration > 8) | (tilt > 60)).astype(int)

df = pd.DataFrame({
    "speed": speed,
    "acceleration": acceleration,
    "tilt": tilt,
    "impact": impact,
    "accident": accident
})

print("\nSample Data:\n")
print(df.head())


# -------------------------------
# 3. Data Visualization
# -------------------------------
plt.figure(figsize=(6,4))
plt.scatter(df["impact"], df["acceleration"], c=df["accident"])
plt.xlabel("Impact Force")
plt.ylabel("Acceleration")
plt.title("Accident Detection Pattern")
plt.show()


# -------------------------------
# 4. Train Machine Learning Model
# -------------------------------
X = df[["speed", "acceleration", "tilt", "impact"]]
y = df["accident"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nModel Performance:\n")
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))


# -------------------------------
# 5. Accident Detection Function
# -------------------------------
def detect_accident(speed, acceleration, tilt, impact):
    data = np.array([[speed, acceleration, tilt, impact]])
    result = model.predict(data)[0]

    if result == 1:
        print("🚨 Accident Detected! Alert Sent + GPS Location")
    else:
        print("✅ Normal Driving")


# -------------------------------
# 6. Example Live Sensor Reading
# -------------------------------
print("\nManual Test Example:\n")
detect_accident(90, 10, 70, 85)


# -------------------------------
# 7. Continuous Monitoring Simulation
# -------------------------------
print("\nVehicle Monitoring Started...\n")

for i in range(5):
    speed = np.random.randint(0, 120)
    acceleration = np.random.uniform(0, 12)
    tilt = np.random.uniform(0, 90)
    impact = np.random.uniform(0, 100)

    print("Sensor Values:")
    print("Speed:", round(speed,2))
    print("Acceleration:", round(acceleration,2))
    print("Tilt:", round(tilt,2))
    print("Impact:", round(impact,2))

    detect_accident(speed, acceleration, tilt, impact)
    print("--------------")
    time.sleep(2)


# -------------------------------
# 8. Save Trained Model
# -------------------------------
joblib.dump(model, "road_accident_model.pkl")
print("\nModel saved successfully as road_accident_model.pkl")


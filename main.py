import matplotlib.pyplot as plt

from src.preprocess import load_data
from src.train_model import train_model
from src.predict import predict_future

data = load_data("data/train.csv")

model = train_model(data)

future_days = [1500,1600,1700,1800]

predictions = predict_future(model,future_days)

print("Future Sales Prediction")

for d,p in zip(future_days,predictions):
    print(d,"->",round(p,2))

plt.figure(figsize=(10,6))

# historical data
plt.scatter(data['Days'],data['Sales'],label="Historical Sales")

# prediction line
plt.plot(future_days,predictions,label="Predicted Sales",linewidth=3)

plt.xlabel("Days")
plt.ylabel("Sales")
plt.title("Sales Prediction Using Historical Data")

plt.legend()

plt.show()
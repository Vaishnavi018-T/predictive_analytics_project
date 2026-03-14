from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def train_model(data):

    X = data[['Days']]
    y = data['Sales']

    model = LinearRegression()

    model.fit(X, y)

    # Predictions on training data
    y_pred = model.predict(X)

    # Model evaluation
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    print("Model Evaluation")
    print("Mean Squared Error:", mse)
    print("R2 Score:", r2)

    return model
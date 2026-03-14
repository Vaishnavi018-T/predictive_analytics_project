import numpy as np

def predict_future(model,days):

    days = np.array(days).reshape(-1,1)

    predictions = model.predict(days)

    return predictions
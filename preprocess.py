import pandas as pd

def load_data(path):

    data = pd.read_csv(path)

    data = data[['Order Date','Sales']]

    # Fix date format (DD/MM/YYYY)
    data['Order Date'] = pd.to_datetime(data['Order Date'], dayfirst=True)

    data['Days'] = (data['Order Date'] - data['Order Date'].min()).dt.days

    return data
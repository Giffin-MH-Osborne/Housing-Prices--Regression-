import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt

enc = LabelEncoder()

def read_dataset(filepath: str):
    df = pd.read_csv(f"data/{filepath}")

    return df

def isolate_target_column(df: pd.DataFrame):
    return df.drop("SalePrice", axis=1), df["SalePrice"]

def encode_categorical(df: pd.DataFrame):
    categorical_columns = df.select_dtypes(include=["str"]).columns.to_list()
    for column in categorical_columns:
        df[column] = enc.fit_transform(df[column])
    return df

def find_nan(df: pd.DataFrame):
    fuck = df.to_numpy()

    null_indices = []
    i = 0
    for entry in fuck:
        if(np.any(np.isnan(entry))):
            null_indices.append(i)
        i += 1
    return null_indices

def feature_selection(X: pd.DataFrame, y: pd.Series, n_values: int):
    #Convert the Series to numpy arrays for chi2 to work with
    selector = SelectKBest(chi2, k=n_values)

    top_features = selector.fit(X.drop(columns=["Id"]), y).get_feature_names_out()
    return top_features

def fit_model(X: pd.DataFrame, y: pd.DataFrame):
    reg = LinearRegression().fit(X, y)
    return reg

def handle_training_set():
    train_df = read_dataset("train.csv")
    X_train, y_train = isolate_target_column(train_df)

    X_train = encode_categorical(X_train)
    
    headers = X_train.columns.values

    null_indices = find_nan(X_train)

    X_train = np.delete(X_train, null_indices, 0)
    y_train = np.delete(y_train, null_indices, 0)

    X_train = pd.DataFrame(X_train, columns=headers)
    y_train = pd.DataFrame(y_train, columns=["SalePrice"])

    top_features = feature_selection(X_train, y_train, 20)
    selected_df = X_train[top_features]
    
    return fit_model(selected_df, y_train), top_features

def handle_testing_set(trained_model: LinearRegression, top_features):
    X_test = read_dataset("test.csv")

    X_test = encode_categorical(X_test)
    
    headers = X_test.columns.values

    null_indices = find_nan(X_test)

    X_test = np.delete(X_test, null_indices, 0)

    X_test = pd.DataFrame(X_test, columns=headers)

    X_top_test = X_test[top_features]

    y_predict = trained_model.predict(X_top_test)

    y_predict_df = pd.DataFrame(y_predict, columns=["SalePrice"])
    y_predict_df.insert(0, "Id", X_test["Id"])
    y_predict_df = y_predict_df.astype({"Id": "Int32"})

    #Write the data to a csv for submission
    y_predict_df.to_csv('data/label_encoded_output.csv', index=False)

if __name__ == "__main__":
    trained_model, top_features = handle_training_set()
    handle_testing_set(trained_model, top_features)


    
    
    
    
    
    
    

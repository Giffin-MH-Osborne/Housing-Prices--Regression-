'''
TODO
1. Feature Selection
    Information Gain
    Chi Square
2. Model Fitting
3. Evaluate
4. Repeat for multiple models

'''
import pandas as pd
import numpy as np
from sklearn.feature_selection import chi2, SelectKBest
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

null_rows = []
#Initialize the OneHotEncoder
enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

def read_data(pathname: str, training = False):
    df = pd.read_csv(f"data/{pathname}")
    if(training):
        train_df, target_df = df.iloc[:,:-1], df.iloc[:,-1:]
        return train_df, target_df
    return df   

def preprocess_data(df: pd.DataFrame, training = False):
    global null_rows, enc

    #Isolate all the columns in the dataframe that contain categorical data
    categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()
    if(training):
        #Run the OneHotEncoder over the Train DataFrame
        encoded = enc.fit_transform(df[categorical_columns])
    else:
        encoded = enc.transform(df[categorical_columns])

    #Save the Encoded Data to a new DataFrame 
    categorical_encoded = pd.DataFrame(encoded, columns = enc.get_feature_names_out(categorical_columns))

    #Combine the Train DataFrame with the Encoded Categorical Data
    encoded = pd.concat([df, categorical_encoded], axis=1)

    #Drop the duplicate categorical columns
    df = encoded.drop(categorical_columns, axis=1)
    headers = df.columns.values
    X = df.to_numpy()

    i = 0

    for entry in X:
        if(np.any(np.isnan(entry))):
            null_rows.append(i)
        i += 1
    X = np.delete(X, null_rows, 0)
    new_df = pd.DataFrame(X, columns=headers)

    return new_df

def preprocess_target(df: pd.DataFrame):
    headers = df.columns.values
    y_train = df.to_numpy()

    y_train = np.delete(y_train, null_rows, 0)

    new_df = pd.DataFrame(y_train, columns=headers)
    return new_df

def feature_selection(df: pd.DataFrame, target_df: pd.DataFrame, n_values: int):
    global null_rows

    categories = df.columns.values
    X_train = df.to_numpy()
    y_train = target_df.to_numpy()

    chi2_stats, p_values = chi2(X_train,y_train)

    selector = SelectKBest(chi2, k = n_values)
    features = selector.fit(df.drop(columns=["Id"]), y_train).get_feature_names_out()
    return features
    
def fit_model(train_df: pd.DataFrame, target_df: pd.DataFrame):
    reg = LinearRegression().fit(train_df, target_df)
    return reg


if __name__ == "__main__":
    #Read the data from the training csv to the DataFrames
    train_df, target_df = read_data("train.csv", True)
    print(len(train_df.columns.values))
    

    #Preprocess the data in the Training DataFrame and the Target DataFrame
    train_df = preprocess_data(train_df, True)
    target_df = preprocess_target(target_df)

    #Gather the n top features
    top_features = feature_selection(train_df, target_df, 60)
    
    #Select the categories in the train set from the top features
    selected__train_df = train_df[top_features]

    #Fit the model to the training data and target data
    trained_model = fit_model(selected__train_df, target_df)
    print(f"Training Score: {trained_model.score(selected__train_df, target_df)}")

    #Read the data from test
    test_df = read_data("test.csv", False)
    
    #Preprocess the data in the target DataFrame
    test_df = preprocess_data(test_df)

    #Select the categories in the test set from the top features
    selected_test_df = test_df[top_features]

    #Use the fitted model to predict the test data
    test_target = trained_model.predict(selected_test_df)

    #Convert the test data into the expected output
    test_target_df = pd.DataFrame(test_target, columns = ["SalePrice"])
    test_target_df.insert(0, "Id", test_df["Id"])
    test_target_df = test_target_df.astype({"Id": "Int32"})

    #Write the data to a csv for submission
    test_target_df.to_csv('data/one_hot_output.csv', index=False)
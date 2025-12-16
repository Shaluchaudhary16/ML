import os
import numpy as np 
import pandas as pd 
import joblib

#sklearn library tool help data preprocessing , model building , evalution 
from sklearn.model_selection import StratifiedShuffleSplit    #spilit data Train + test
from sklearn.pipeline import Pipeline                         #procssing step to add in sequence
from sklearn.compose import ColumnTransformer                 # numerical and categorical feature handle together
from sklearn.impute import SimpleImputer                      #for numerical feature missing value handle mean median , medain or statstic data assume value
from sklearn.preprocessing import StandardScaler, OneHotEncoder #categorical data divided types

#model using random classifier-
from sklearn.ensemble import RandomForestRegressor

#They craeting two .pkl file and read 
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"        #incoming data tranform same like training data



def build_pipeline(num_attribs , cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),         #in numerical Nil space takes median value
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))     #categorical data divided in num with one hot encoding
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
     housing = pd.read_csv("housing.csv")
     housing['income_cat'] = pd.cut(housing["median_income"], 
                                   bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                   labels=[1, 2, 3, 4, 5])
   
     split = StratifiedShuffleSplit(n_splits=1, test_size= 0.2 , random_state= 42) #n.spilit = one time spilit , test_size= 20% and 80%spilit , random-spilit = result same every time
     for train_index, test_index in split.split(housing, housing['income_cat']): 
       # _-test test ignore need train data 
       housing.loc[test_index].drop("income_cat",axis=1).to_csv("input.csv",index =False)
        #gaenaerate test , in input csv file
       housing = housing.loc[train_index].drop("income_cat",axis=1)#sepraete labels and feture

       housing_labels = housing["median_house_value"] .copy()  
       housing_features = housing.drop("median_house_value", axis=1)  #features data drop median house value
    
       num_attribs = housing_features.drop("ocean_proximity",axis=1).columns.tolist() #columns.tolist()- numeical as list get
       cat_attribs = ["ocean_proximity"]

       Pipeline = build_pipeline(num_attribs , cat_attribs)
       housing_prepared = Pipeline.fit_transform(housing_features)

       model= RandomForestRegressor(random_state=42)
       model.fit(housing_prepared, housing_labels)

 #save model and pipeline
       joblib.dump(model , MODEL_FILE)
       joblib.dump(Pipeline,PIPELINE_FILE)


       print("Model Is Trained! Congrats.")

else:
    #lets do inference-incomind data used model predict data
    model = joblib.load(MODEL_FILE)
    Pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transformed_input = Pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data["median_house_value"] = predictions

    input_data.to_csv("output.csv",index=False) #false if not put index start with 0 , 1, 2
    print("Reault saved to output.csv!")










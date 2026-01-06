import pandas as pd
from sklearn import linear_model

df = pd.read_csv('homeprices.csv')
# print(df)

# training the linear regression model
model = linear_model.LinearRegression()
model.fit(df[['area']],df.price)
print(model.predict([[5000]]))

import pickle

# writing the model into file using pickle module
with open('model_pickle','wb') as f:
    pickle.dump(model,f)

# Loading the model from the file
with open('model_pickle','rb') as f:
    mp = pickle.load(f)
print(mp.predict([[5000]]))

import joblib

# writing the model using joblib
joblib.dump(model,'model_joblib')

# Reading file to re-create model
mj = joblib.load('model_joblib')
print(mj.predict([[5000]]))
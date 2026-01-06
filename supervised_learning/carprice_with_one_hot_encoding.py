from math import remainder

import pandas as pd
from sklearn import linear_model
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

df = pd.read_csv('carprices.csv')
dummies = pd.get_dummies(df['Car Model'],dtype=int)
merged_df = pd.concat([df,dummies],axis='columns')

# remove the one dummy variable column to prevent dummy variable trap
merged_df = merged_df.drop(['Audi A5','Car Model'],axis=1)

# Model training
X = merged_df.drop(['Sell Price($)'],axis='columns')
y = merged_df['Sell Price($)']
model = linear_model.LinearRegression()
model.fit(X,y)
# price1 = model.predict([[45000,4,0,1]])
# price2 = model.predict([[86000,7,1,0]])
# print(f'Price1 {price1}, Price2 {price2}, Model Accuracy {model.score(X,y)}')


# One hot Encoding using sklearn
df1 = df
X1 = df1[['Car Model','Mileage','Age(yrs)']]
y1 = df1['Sell Price($)']
ct = ColumnTransformer(
    transformers = [
        ('car_model_ohe',OneHotEncoder(drop='first',sparse_output=False),['Car Model'])
    ],
    remainder='passthrough'
)

x_encoded = ct.fit_transform(X1)
# print(x_encoded)

# convert the encoded data into dataframe
# x_encoded_df = pd.DataFrame(
#     x_encoded,
#     columns=ct.get_feature_names_out()
# )
# print(x_encoded_df)

model_sk = linear_model.LinearRegression()
model_sk.fit(x_encoded,y1)
price1 = model_sk.predict([[0,1,45000,4]])
price2 = model_sk.predict([[1,0,86000,7]])
print(f'Price1 {price1}, Price2 {price2}, Model Accuracy {model_sk.score(x_encoded,y1)}')


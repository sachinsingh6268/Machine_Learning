from math import remainder

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer


df = pd.read_csv('homeprices_1.csv')

# create numerical(0/1) values for town column values
dummies = pd.get_dummies(df.town,dtype=int)

merged = pd.concat([df,dummies],axis='columns')

# we remove one of the dummy variable column to prevent dummy variable trap
final_df = merged.drop(['town','robinsville'],axis='columns')

# print(final_df)

# Training the linear regression model
model = LinearRegression()
X = final_df.drop('price',axis='columns')
Y = final_df.price
model.fit(X,Y)

# predictions based on the trained model
# print(model.predict([[2800,0,0]]))
# print(model.predict([[3400,0,1]]))
# print(model.score(X,Y))

# CREATING DUMMY VALUES USING sklearn
df1 = pd.read_csv('homeprices_1.csv')
le = LabelEncoder()
df1.town = le.fit_transform(df1.town)
X1 = df1[['town','area']]
Y1 = df1.price


ct = ColumnTransformer(
    transformers = [
        ('town_ohe', OneHotEncoder(sparse_output=False),['town'])
    ],
    remainder='passthrough'
)
X1 = ct.fit_transform(X1)
X1 = np.delete(X1,0,axis=1)
# print(X1)

model.fit(X1,Y1)

print(model.predict([[1,0,2800]]))
print(model.predict([[0,1,3400]]))

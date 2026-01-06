import pandas as pd
from sklearn import linear_model
import matplotlib.pyplot as plt


df = pd.read_csv('homeprices_multi.csv')
# print(df.head())

# data preprocessing (preparing the data to train the ml model)
bedroom_median = df.bedrooms.median()
df.bedrooms = df.bedrooms.fillna(bedroom_median)

# plt.scatter(df.area,df.price)
# plt.show()

# Now training the regression model based on the dataset available
reg = linear_model.LinearRegression()
reg.fit(df[['area','bedrooms','age']],df.price)
# print(reg.coef_)
# print(reg.intercept_)
print(reg.predict([[3000,3,40]]))
# print(112.06244194*3000+23388.88007794*3-3231.71790863*40+221323.00186540396)
print(reg.predict([[2500,4,5]]))
import pandas as pd
from sklearn import linear_model
import matplotlib
import matplotlib.pyplot as plt

df = pd.read_csv('homeprices.csv')

plt.xlabel('area (sqr feet)')
plt.ylabel('price (US$)')
plt.scatter(df.area,df.price,color='red',marker='+')

# plt.show()

# create a linearRegression object
reg = linear_model.LinearRegression()
reg.fit(df[['area']],df.price)

# print(reg.coef_)
# print(reg.intercept_)
#
# print(reg.predict(pd.DataFrame({'area':[3300]})))

# predicting prices for list of areas
areas_df = pd.read_csv("areas.csv")
# print(areas_df.head(3))

predicated_prices = reg.predict(areas_df)
# print(predicated_prices)
areas_df['price'] = predicated_prices
print(areas_df.head())

areas_df.to_csv("predicted_prices.csv",index=False)
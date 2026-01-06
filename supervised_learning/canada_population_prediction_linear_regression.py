import pandas as pd
from sklearn import linear_model
import matplotlib.pyplot as plt

df = pd.read_csv("canada_per_capita_income.csv")

# plot the graph for the data distribution
plt.xlabel('year')
plt.ylabel('per capita income (US$)')
plt.scatter(df.year,df['per capita income (US$)'])
plt.show()

# let's create & train the model with data available
reg_model = linear_model.LinearRegression()
reg_model.fit(df[['year']],df['per capita income (US$)'])
print(reg_model.predict(pd.DataFrame({'year':[2020]})))

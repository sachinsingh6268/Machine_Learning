import pandas as pd
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression

df = pd.read_csv('carprices_1.csv')
# print(df.head())

# plt.scatter(df.Mileage,df['Age(yrs)'])
# plt.show()
#
# plt.scatter(df.Mileage,df['Sell Price($)'])
# plt.show()

X = df[['Mileage','Age(yrs)']]
y = df['Sell Price($)']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Now we will be training & testing the data produced
model = LinearRegression()
model.fit(X_train,y_train)
print(model.predict(X_test))
print(y_test)
print(model.score(X_test,y_test))
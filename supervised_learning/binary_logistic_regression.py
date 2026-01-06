# logistic regression is one of the techniques used for solving classification problems
# Types of classification --> Binary & MultiClass Classification

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('insurance_data.csv')
# print(df.head())

plt.scatter(df.age,df.bought_insurance,marker='+',color='red')
# plt.show()

# train split data for training & testing
X_train, X_test, y_train, y_test = train_test_split(df[['age']],df['bought_insurance'],train_size=0.8)
# print(X_train)

# creating & training the model
model = LogisticRegression()
model.fit(X_train,y_train)
# print(model.predict(X_test))
print(X_test)
# print(model.score(X_test,y_test))


# predicting the probability of the event happening
print(model.predict_proba(X_test))
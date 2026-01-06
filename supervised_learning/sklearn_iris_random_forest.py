import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

flowers = load_iris()
# print(dir(flowers))

# creating a dataframe
df = pd.DataFrame(data=flowers.data,columns=flowers.feature_names)
# print(df.head())

# splitting data into training & test
X_train, X_test, y_train, y_test = train_test_split(df,flowers.target,test_size=0.2)
# print(len(X_train))

# model training
model = RandomForestClassifier(n_estimators=20)
model.fit(X_train,y_train)
print(model.score(X_test,y_test))
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix

digits = load_digits()
# print(dir(digits))

# creating dataframe
df = pd.DataFrame(digits.data)
df['target'] = digits.target
# print(df.head())

# splitting the data into training & test
X_train, X_test, y_train, y_test = train_test_split(df.drop('target',axis='columns'),df.target,test_size=0.2,random_state=10)
# print(len(X_train))

# model training
model = RandomForestClassifier(n_estimators=40)
model.fit(X_train,y_train)
# print(model.score(X_test,y_test))

# Now let's analyze the confusion matrix
y_predicted = model.predict(X_test)
cm = confusion_matrix(y_test,y_predicted)
print(cm) # VISUALIZE USING seaborn LIBRARY
from unittest.mock import inplace

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import tree

df = pd.read_csv('../data/titanic.csv')
df = df[['Survived','Pclass','Sex','Age','Fare']]
# print(df.info())

# for persons age not available, put the average age
avg_age = df['Age'].mean()
df.fillna(value=avg_age,inplace=True)

# convert 'Sex' into numerical values
le_sex = LabelEncoder()
df['sex_flag'] = le_sex.fit_transform(df.Sex)
df = df.drop('Sex',axis=1)
# print(df.head())

# dividing into training & test data
input_df = df.drop('Survived',axis='columns')
output_series = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(input_df,output_series,test_size=0.2,random_state=10)
# print(X_train.head())

# training the model
model = tree.DecisionTreeClassifier()
model.fit(X_train,y_train)
# print(model.predict(X_test))

print(model.score(X_test,y_test))
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn import tree

df = pd.read_csv('salaries.csv')
# print(df.head())

# using one hot encoding to get numerical values
company_le = LabelEncoder()
job_le = LabelEncoder()
degree_le = LabelEncoder()

df['company_n'] = company_le.fit_transform(df['company'])
df['job_n'] = job_le.fit_transform(df['job'])
df['degree_n'] = degree_le.fit_transform(df['degree'])

input_df = df.drop(columns=['company','job','degree','salary_more_than_100k'],axis='columns')
target_se = df['salary_more_than_100k']

# divide into training & test data
X_train, X_test, y_train, y_test = train_test_split(input_df,target_se,test_size=0.2,random_state=32)

# model training
model = tree.DecisionTreeClassifier()
model.fit(X_train,y_train)
print(model.predict(X_test))
print(model.score(X_test,y_test))

# DISCUSS DIFFERENT IMPURITY MECHANISM LIKE gini vs entropy
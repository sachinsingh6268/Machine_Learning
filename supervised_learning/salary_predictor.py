import pandas as pd
from sklearn import linear_model
from word2number import w2n

df = pd.read_csv('hiring.csv')
# print(df.head())

# Data pre-processing
df.experience = df.experience.fillna('zero')
df['test_score(out of 10)'] = df['test_score(out of 10)'].fillna(df['test_score(out of 10)'].median())

# As linear regression works on numerical values, need to convert string to numbers
df.experience = df.experience.map(lambda x:w2n.word_to_num(x))
# print(df)

# training the model
reg = linear_model.LinearRegression()
reg.fit(df[['experience','test_score(out of 10)','interview_score(out of 10)']],df['salary($)'])

print(reg.predict([[2,9,6]]))
print(reg.predict([[12,10,10]]))
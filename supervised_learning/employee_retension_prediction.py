import pandas as pd
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


df = pd.read_csv('HR_comma_sep.csv')

# get the employees left
# df_left = df[df['left']==1]
# print(df_left.shape)

# get the employees retained
# df_retained = df[df['left']==0]
# print(df_retained.shape)

# Average values for each column for exploration purpose
df_agg = df.groupby('left').mean(numeric_only=True)
# print(df_agg)

# pd.crosstab(df.salary,df.left).plot(kind='bar')
# plt.show()
#
# pd.crosstab(df.Department,df.left).plot(kind='bar')
# plt.show()

# get the relevant columns to make predictions
sub_df = df[['satisfaction_level','salary','average_monthly_hours','promotion_last_5years','left']]

# get the numerical values for salary
dummy_df = pd.get_dummies(sub_df.salary,prefix='salary',dtype=int)

# merge dataframes
merged_df = pd.concat([sub_df,dummy_df],axis='columns')

# drop a dummy variable column to prevent dummy variable trap
final_df = merged_df.drop(columns=['salary','salary_high'],axis='columns')

# split the data into training & testing data
X = final_df[['satisfaction_level','average_monthly_hours','promotion_last_5years','salary_low','salary_medium']]
X_train, X_test, y_train, y_test = train_test_split(X,final_df['left'],test_size=0.2,random_state=42)

# model training with the training data
model = LogisticRegression()
model.fit(X_train,y_train)
print(model.predict(X_test))
print(model.score(X_test,y_test))
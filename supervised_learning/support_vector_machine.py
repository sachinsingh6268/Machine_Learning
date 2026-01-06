import pandas as pd 
from sklearn.datasets import load_iris
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

data = load_iris()
# print(dir(data))
# print(data['feature_names'])
# print(data.target_names)

df = pd.DataFrame(data=data['data'],columns=data.feature_names)
df['target'] = data.target
df['target_name'] = df['target'].apply(lambda x:data.target_names[x])

# print(df.head())

# df0 = df[df.target==0]
# df1 = df[df.target==1]
# df2 = df[df.target==2]
#
# plt.xlabel('petal length (cm)')
# plt.ylabel('petal width (cm)')
# plt.scatter(df1['petal length (cm)'],df1['petal width (cm)'],color='red',marker='+')
# plt.scatter(df2['petal length (cm)'],df2['petal width (cm)'],color='green')
# plt.show()

# splitting into training & test data
X = df.drop(columns=['target','target_name'],axis='columns')
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=10)
# print(len(X_train))

# model training
model = SVC(kernel='rbf')
model.fit(X_train,y_train)
print(model.score(X_test,y_test))
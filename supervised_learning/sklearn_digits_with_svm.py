import pandas as pd
from sklearn.datasets import load_digits
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

data = load_digits()
print(dir(data))
# print(data.data)
# print(data.feature_names)
# print(data.target)

# create the dataframe
df = pd.DataFrame(data=data.data,columns=data.feature_names)
df['target'] = data.target
# print(df.head())

# df0 = df[df.target==0]
# df1 = df[df.target==1]
# df2 = df[df.target==2]

# plt.xlabel('pixel_0_3')
# plt.ylabel('pixel_0_4')
# plt.scatter(df0['pixel_0_3'],df0['pixel_0_4'],color='red',marker='+')
# plt.scatter(df1['pixel_0_3'],df1['pixel_0_4'],color='green')
# plt.show()

# dividing into training & test data
X = df.drop('target',axis='columns')
y = df.target
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=.3)
# print(len(X_train))

# model training
model = SVC(kernel='linear')
model.fit(X_train,y_train)
print(model.score(X_test,y_test))
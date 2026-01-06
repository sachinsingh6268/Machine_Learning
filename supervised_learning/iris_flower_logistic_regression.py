from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

# get the iris flower sample data
flowers = load_iris()
# print(dir(flowers))
# print(type(flowers['data']),type(flowers['target']))

# dividing data into training & test
X_train, X_test, y_train, y_test = train_test_split(flowers['data'],flowers['target'],test_size=0.2)
# print(len(X_train),len(X_test))

# training the model
model = LogisticRegression()
model.fit(X_train,y_train)
print(model.score(X_test,y_test))
print(model.predict(X_test))
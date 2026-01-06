from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_digits

digits = load_digits()
# print(dir(digits))

# plt.gray()
# plt.matshow(digits['images'][0],cmap='gray')
# plt.show()

# print(digits['data'][0])
# print(digits['target'][0])

# dividing into training & test data
X_train, X_test, y_train, y_test = train_test_split(digits['data'],digits['target'],test_size=0.2)

# training the model
model = LogisticRegression()
model.fit(X_train,y_train)
print(model.score(X_test,y_test))
print(model.predict(digits['data'][0:11]))

# DISCUSS THE CONFUSION MATRIX IN A MODEL

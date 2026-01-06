from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits

digits = load_digits()

# split data into training & test
X_train, X_test, y_train, y_test = train_test_split(digits.data,digits.target,test_size=0.3)

# using LogisticRegression
model_le = LogisticRegression(max_iter=1000)
model_le.fit(X_train,y_train)
# print(model_le.score(X_test,y_test))

# using svm
model_svm = SVC()
model_svm.fit(X_train,y_train)
# print(model_svm.score(X_test,y_test))

# using RandomForest
model_rf = RandomForestClassifier()
model_rf.fit(X_train,y_train)
# print(model_rf.score(X_test,y_test))

# using Kfold to train model more effectively
kf = KFold(n_splits=3)

for train_index, test_index in kf.split([1,2,3,4,5,6,7,8,9]):
    # print(type(train_index),test_index)
    pass

def get_score(model, X_train, X_test, y_train, y_test):
    model.fit(X_train,y_train)
    return model.score(X_test,y_test)

folds = StratifiedKFold(n_splits=3)
score_lr = []
score_svm = []
score_rf = []

for train_index, test_index in folds.split(digits.data, digits.target):
    X_train, X_test, y_train, y_test = digits.data[train_index], digits.data[test_index],\
                                        digits.target[train_index], digits.target[test_index]
    score_lr.append(get_score(LogisticRegression(max_iter=1000),X_train,X_test,y_train,y_test))
    score_svm.append(get_score(SVC(), X_train, X_test, y_train, y_test))
    score_rf.append(get_score(RandomForestClassifier(), X_train, X_test, y_train, y_test))

print(score_lr,score_svm,score_rf)

# OR WE CAN USE THE BUILT-IN METHODS AVAILABLE IN sklearn TO GET THE SCORE
scores_le = cross_val_score(LogisticRegression(max_iter=1000),digits.data,digits.target,cv=3)
scores_svm = cross_val_score(SVC(),digits.data,digits.target,cv=4)
scores_rf = cross_val_score(RandomForestClassifier(),digits.data,digits.target,cv=6)

print(scores_le,scores_svm,scores_rf)
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

flowers = load_iris()
print(dir(flowers))

# split data into training & test
# X_train, X_test, y_train, y_test = train_test_split(flowers.data,flowers.target,test_size=0.3)

# create a method to get model score
def get_score(model, x_trn, x_tst, y_trn, y_tst):
    model.fit(x_trn,y_trn)
    return model.score(x_tst,y_tst)

# using logistic Regression
# score_lr = get_score(LogisticRegression(),X_train,X_test,y_train,y_test)
# print(score_lr)

# using svm
# score_svm = get_score(SVC(),X_train,X_test,y_train,y_test)
# print(score_svm)

# using RandomForest
# score_rf = get_score(RandomForestClassifier(),X_train,X_test,y_train,y_test)
# print(score_rf)

# using k fold cross validation
kf = StratifiedKFold(n_splits=5)

scores_lr = []
scores_svm = []
scores_rf = []
for train_index, test_index in kf.split(flowers.data,flowers.target):
    X_train, X_test, y_train, y_test = flowers.data[train_index], flowers.data[test_index]\
                                        ,flowers.target[train_index], flowers.target[test_index]
    scores_lr.append(get_score(LogisticRegression(max_iter=1000),X_train, X_test, y_train, y_test))
    scores_svm.append(get_score(SVC(),X_train, X_test, y_train, y_test))
    scores_rf.append(get_score(RandomForestClassifier(),X_train, X_test, y_train, y_test))

print(scores_lr,scores_svm,scores_rf)


# using sklearn built-in method for k-fold cross validation
scores_lr = cross_val_score(LogisticRegression(max_iter=1000),flowers.data,flowers.target,cv=3)
scores_svm = cross_val_score(SVC(),flowers.data,flowers.target,cv=4)
scores_rf = cross_val_score(RandomForestClassifier(),flowers.data,flowers.target,cv=5)
print(scores_lr,scores_svm,scores_rf)



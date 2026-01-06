import pandas as pd
from sklearn.datasets import load_iris
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

flowers = load_iris()
# print(flowers.data[:5],flowers.feature_names)

# create dataframe
df = pd.DataFrame(data=flowers.data,columns=flowers.feature_names)

# drop the sepal length & width feature for simplicity
df.drop(columns=['sepal length (cm)','sepal width (cm)'],inplace=True)

# plotting the graph
# plt.scatter(df['petal length (cm)'],df['petal width (cm)'])
# plt.show()

# now predict the cluster
km = KMeans(n_clusters=2)
y_predicted = km.fit_predict(df[['petal length (cm)','petal width (cm)']])
df['cluster'] = y_predicted
# print(df.head())

# now plot the graph for the clusters
# df0 = df[df['cluster']==0]
# df1 = df[df['cluster']==1]

# plt.xlabel('petal length (cm)')
# plt.ylabel('petal width (cm)')
#
# plt.scatter(df0['petal length (cm)'],df0['petal width (cm)'],color='green',label='cluster 1')
# plt.scatter(df1['petal length (cm)'],df1['petal width (cm)'],color='red',label='cluster 2')
# plt.legend()
# plt.show()

# creating data with proper scale
scaler = MinMaxScaler()
scaler.fit(df[['petal length (cm)']])
df['petal_length'] = scaler.transform(df[['petal length (cm)']])
scaler.fit(df[['petal width (cm)']])
df['petal_width'] = scaler.transform(df[['petal width (cm)']])
# print(df.head())

# get the cluster size based on new scale
km1 = KMeans(n_clusters=2)
y_predicted_1 = km1.fit_predict(df[['petal_length','petal_width']])
df['cluster_1'] = y_predicted_1

# draw graph with new scale data
# df00 = df[df['cluster_1']==0]
# df01 = df[df['cluster_1']==1]
#
# plt.xlabel('petal length')
# plt.ylabel('petal width')
#
# plt.scatter(df00['petal_length'],df00['petal_width'],color='green',label='cluster 1')
# plt.scatter(df01['petal_length'],df01['petal_width'],color='red',label='cluster 2')
# plt.scatter(km1.cluster_centers_[:,0],km1.cluster_centers_[:,1],color='purple',label='centroid',marker='*')
# plt.legend()
# plt.show()

# find k values using Elbow method
k_rng = range(1,10)
sse = []
for k in k_rng:
    km_ = KMeans(n_clusters=k)
    km_.fit(df[['petal_length','petal_width']])
    sse.append(km_.inertia_)

# plot the elbow plot to get the optimal value of k
plt.xlabel('K')
plt.ylabel('sum squared error')
plt.plot(k_rng,sse)
plt.show()


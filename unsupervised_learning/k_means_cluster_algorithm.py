import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('../data/income.csv')
# print(df.head())

# plt.scatter(df.Age,df['Income($)'],color='blue')
# plt.show()

# create the KMeans object
km = KMeans(n_clusters=3)

# train & predict the clusters for the data
# y_predicted = km.fit_predict(df[['Age','Income($)']])
# print(y_predicted)

# df['cluster'] = y_predicted
# print(df.head())

# df0 = df[df['cluster']==0]
# df1 = df[df['cluster']==1]
# df2 = df[df['cluster']==2]


# plt.scatter(df0['Age'],df0['Income($)'],color='red',label='cluster 1')
# plt.scatter(df1['Age'],df1['Income($)'],color='green',label='cluster 2')
# plt.scatter(df2['Age'],df2['Income($)'],color='black',label='cluster 3')
#
# plt.xlabel('Age')
# plt.ylabel('Income($)')
# plt.legend()

# plt.show()

# we need to do the proper scaling(as part of preprocessing) in both axes
scaler = MinMaxScaler()
scaler.fit(df[['Age']])
df['Age_scaled'] = scaler.transform(df[['Age']])
scaler.fit(df[['Income($)']])
df['Income_scaled'] = scaler.transform(df[['Income($)']])
# print(df.head())

# Now plot graphs with data in proper scale
y_predicted_1 = km.fit_predict(df[['Age_scaled','Income_scaled']])
df['cluster_1'] = y_predicted_1

# plot graphs
df00 = df[df['cluster_1']==0]
df01 = df[df['cluster_1']==1]
df02 = df[df['cluster_1']==2]

# plt.xlabel('Age_Scaled')
# plt.ylabel('Income_Scaled')
# plt.scatter(df00['Age_scaled'],df00['Income_scaled'],color='green',label='Cluster_1')
# plt.scatter(df01['Age_scaled'],df01['Income_scaled'],color='red',label='Cluster_2')
# plt.scatter(df02['Age_scaled'],df02['Income_scaled'],color='black',label='Cluster_3')
# plt.scatter(km.cluster_centers_[:,0],km.cluster_centers_[:,1],color='violet',marker='*',label='centroid')
# plt.legend()
# plt.show()

# print(km.cluster_centers_)

# Now we will try to find out K value with help of Elbow Technique
k_range = range(1,10)
sse = []
for k in k_range:
    km = KMeans(k)
    km.fit(df[['Age_scaled','Income_scaled']])
    sse.append(km.inertia_)

# Now plot the graph for k values v/s sum of squared error
plt.xlabel('K')
plt.ylabel('sum of squared error')
plt.plot(k_range,sse)
plt.show()
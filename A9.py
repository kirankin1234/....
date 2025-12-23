import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score


df = pd.read_csv("penguins.csv")


true_labels = df["species"]


df = df.drop(columns=["species"])
df = df.dropna()

X = df.select_dtypes(include=["float64"])


scalar=StandardScaler()
X_scaled=scalar.fit_transform(X)




kmeans = KMeans(n_clusters=3, random_state=1)
kmeans_labels = kmeans.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels)
plt.title("KMeans Clustering")
plt.show()



agg = AgglomerativeClustering(n_clusters=3)
agg_labels = agg.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=agg_labels)
plt.title("KMeans Clustering")
plt.show()


db = DBSCAN(eps=0.8, min_samples=5)
db_labels = db.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=db_labels)
plt.title("DBSCAN Clustering")
plt.show()
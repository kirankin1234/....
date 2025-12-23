
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report



from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.iforest import IForest


df = pd.read_csv("creditcardfraud_normalised.csv") 
print("Dataset shape:", df.shape)
print(df.head())

X = df.drop("class", axis=1)
y_true = df["class"]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


knn = KNN()
lof = LOF()
iforest = IForest()


knn.fit(X_scaled)
lof.fit(X_scaled)
iforest.fit(X_scaled)


y_knn = knn.labels_
y_lof = lof.labels_
y_iforest = iforest.labels_


y_ensemble = (y_knn + y_lof + y_iforest) >= 2
y_ensemble = y_ensemble.astype(int)


print("\n--- KNN Performance ---")
print(classification_report(y_true, y_knn))

print("\n--- LOF Performance ---")
print(classification_report(y_true, y_lof))

print("\n--- Isolation Forest Performance ---")
print(classification_report(y_true, y_iforest))

print("\n--- Ensemble Performance ---")
print(classification_report(y_true, y_ensemble))


plt.figure(figsize=(8,6))
plt.scatter(X_scaled[y_ensemble==0,0], X_scaled[y_ensemble==0,1], s=5, label='Normal')
plt.scatter(X_scaled[y_ensemble==1,0], X_scaled[y_ensemble==1,1], s=20, c='red', label='Anomaly')
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Anomalies detected by Ensemble")
plt.legend()
plt.show()


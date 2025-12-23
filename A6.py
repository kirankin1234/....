import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
lr = LogisticRegression()
dt = DecisionTreeClassifier()

# Train & test without noise
lr.fit(X_train, y_train)
dt.fit(X_train, y_train)

print("Accuracy without noise")
print("Logistic Regression:", accuracy_score(y_test, lr.predict(X_test)))
print("Decision Tree:", accuracy_score(y_test, dt.predict(X_test)))

# Add noise
noise = 0.1 * np.random.normal(size=X_train.shape)
X_train_noise = X_train + noise
X_test_noise = X_test + noise[:len(X_test)]

# Train & test with noise
lr.fit(X_train_noise, y_train)
dt.fit(X_train_noise, y_train)

print("\nAccuracy with noise")
print("Logistic Regression:", accuracy_score(y_test, lr.predict(X_test_noise)))
print("Decision Tree:", accuracy_score(y_test, dt.predict(X_test_noise)))

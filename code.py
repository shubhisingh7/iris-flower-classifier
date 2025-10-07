from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset
iris = load_iris()
X = iris.data      # features: sepal length, sepal width, petal length, petal width
y = iris.target    # labels: 0,1,2

# 2. Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train classifier
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# 4. Test the classifier
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 5. Predict a new sample
# Example: sepal length=5.1, sepal width=3.5, petal length=1.4, petal width=0.2
sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = clf.predict(sample)
print("Predicted class:", iris.target_names[prediction[0]])

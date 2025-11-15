import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Load the dataset
print("Loading Olivetti Faces dataset...")
data = fetch_olivetti_faces(shuffle=True, random_state=42)
X, y = data.data, data.target

# 2. Split the data: 70% train, 30% test
print("Splitting data into 70% train and 30% test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 3. Train the Decision Tree Classifier
print("Training Decision Tree Classifier...")
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 4. Save the model
model_filename = 'savedmodel.pth'
joblib.dump(clf, model_filename)
print(f"Model saved as {model_filename}")

# Optional: Save test data for the test script to use later
# This helps ensure the test script uses the exact same split
joblib.dump((X_test, y_test), 'test_data.pkl')
print("Test data saved as test_data.pkl")
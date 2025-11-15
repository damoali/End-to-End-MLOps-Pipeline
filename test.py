import joblib
from sklearn.metrics import accuracy_score

# 1. Load the saved model
model_filename = 'savedmodel.pth'
print(f"Loading model from {model_filename}...")
clf = joblib.load(model_filename)

# 2. Load the test data (saved during training to ensure consistency)
print("Loading test data...")
X_test, y_test = joblib.load('test_data.pkl')

# 3. Compute accuracy
predictions = clf.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------
# Update this path if your parquet file is in a different folder
PARQUET_FILE = "train-00000-of-00001.parquet"

try:
    df = pd.read_parquet(PARQUET_FILE)
    print(f"Successfully loaded {len(df)} rows.")
except FileNotFoundError:
    print(f"Error: Could not find '{PARQUET_FILE}'. Make sure the file is in the same folder as this script, or provide the full file path.")
    exit()

# ---------------------------------------------------------
# 2. Separate Features (X) and Target (y)
# ---------------------------------------------------------
X = df['sms']
y = df['label']

# ---------------------------------------------------------
# 3. Train/Test Split
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------------------------------------
# 4. Vectorization (Text to Numbers)
# ---------------------------------------------------------
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# ---------------------------------------------------------
# 5. Train the Model
# ---------------------------------------------------------
model = MultinomialNB(alpha=0.1)
model.fit(X_train_vectorized, y_train)

# ---------------------------------------------------------
# 6. Evaluate the Model
# ---------------------------------------------------------
predictions = model.predict(X_test_vectorized)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, predictions, target_names=['Ham (0)', 'Spam (1)']))

# ---------------------------------------------------------
# 7. Test it yourself!
# ---------------------------------------------------------
print("\n--- Try it out ---")
custom_messages = [
    "Hey, are we still on for lunch tomorrow?",
    "CONGRATULATIONS! You have won a $1000 Walmart gift card. Click here to claim your prize now!"
]
custom_vectorized = vectorizer.transform(custom_messages)
custom_predictions = model.predict(custom_vectorized)

for msg, pred in zip(custom_messages, custom_predictions):
    label = "Spam" if pred == 1 else "Not Spam"
    print(f"Message: '{msg}' --> Prediction: {label}")

    import joblib

# ... (All your previous training code) ...

# Save the model and the vectorizer to your hard drive
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'spam_vectorizer.pkl')

print("Model and vectorizer saved successfully!")
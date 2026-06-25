import joblib

# 1. Load your saved model and vectorizer
try:
    model = joblib.load('spam_model.pkl')
    vectorizer = joblib.load('spam_vectorizer.pkl')
except FileNotFoundError:
    print("Error: Could not find the model files. Make sure you are in the right folder.")
    exit()

print("---Interactive Spam Detector ---")
print("Type 'quit' or 'exit' to stop the program.\n")

# 2. Create a continuous loop
while True:
    # Get input directly from the terminal
    user_msg = input("Enter a message: ")

    # Check if you want to close the program
    if user_msg.lower() in ['quit', 'exit']:
        print("Closing detector. Goodbye!")
        break

    # If you just hit Enter by accident, ignore it
    if not user_msg.strip():
        continue

    # 3. Convert the text to numbers and predict
    msg_vectorized = vectorizer.transform([user_msg])
    prediction = model.predict(msg_vectorized)

    # 4. Print the result
    if prediction[0] == 1:
        print("   -->Result: SPAM\n")
    else:
        print("   -->Result: Safe (Not Spam)\n")
        
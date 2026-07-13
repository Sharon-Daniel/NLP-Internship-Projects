import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Sample Dataset
data = {
    'email_text': [
        'Hey, are we still meeting up for lunch today at 1 PM?',
        'CONGRATULATIONS! You have won a free $1000 Walmart gift card! Click here now!',
        'Please review the attached project documentation before tomorrow morning.',
        'URGENT: Your bank account has been compromised. Verify your password at this link.',
        'Can you send me the notes from yesterday\'s computer science lecture?',
        'Get rich quick! Make $5000 a day working from home. No experience needed.'
    ],
    'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam']
}

df = pd.DataFrame(data)

# 2. Split Data
X = df['email_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Vectorization (Bag of Words technique)
vectorizer = CountVectorizer(stop_words='english')
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)

# 4. Train Model (Naive Bayes works exceptionally well for spam filtering)
classifier = MultinomialNB()
classifier.fit(X_train_counts, y_train)

# 5. Evaluate
predictions = classifier.predict(X_test_counts)
print(f"Spam Classifier Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%\n")

# 6. Test with your own text
def check_email(text):
    text_counts = vectorizer.transform([text])
    result = classifier.predict(text_counts)[0]
    print(f"Email: \"{text}\" -> Type: {result.upper()}")

print("--- Testing Custom Emails ---")
check_email("Let me know when you push the final code to the main branch.")
check_email("WINNER!! claim your luxury cruise trip ticket immediately!!!")

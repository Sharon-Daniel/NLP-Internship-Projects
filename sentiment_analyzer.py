import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Sample Dataset (In a real project, replace this with a larger CSV file)
data = {
    'review': [
        'I absolutely loved this movie! The acting was incredible.',
        'Total waste of time. The plot made absolutely no sense.',
        'A brilliant masterpiece. I would highly recommend it to everyone.',
        'Worst film I have seen all year. Terrible acting and directing.',
        'It was okay, nothing special but had some fun moments.',
        'Amazing visuals and a spectacular performance by the main lead.',
        'Horrible. I fell asleep halfway through the movie.',
        ' provide a great cinematic experience with an excellent soundtrack.'
    ],
    'sentiment': ['positive', 'negative', 'positive', 'negative', 'negative', 'positive', 'negative', 'positive']
}

df = pd.DataFrame(data)

# 2. Split Data into Features and Labels
X = df['review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Text Preprocessing (Convert text to numbers using TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4. Train the Model (Logistic Regression)
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# 5. Evaluate the Model
predictions = model.predict(X_test_tfidf)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, predictions))

# 6. Test with your own custom input
def predict_new_review(text):
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)[0]
    print(f"Review: \"{text}\" -> Predicted Sentiment: {prediction.upper()}")

print("\n--- Testing Custom Reviews ---")
predict_new_review("The storyline was beautiful and very moving.")
predict_new_review("Don't watch it. It was incredibly boring.")

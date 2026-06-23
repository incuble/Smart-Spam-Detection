from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = [
    "Win money now",
    "Claim your prize",
    "Hello friend",
    "Let's meet tomorrow"
]

labels = ["spam", "spam", "ham", "ham"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

model = MultinomialNB()
model.fit(X, labels)

test = vectorizer.transform(["Congratulations! You won cash"])
print(model.predict(test))
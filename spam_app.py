from flask import Flask, render_template, request
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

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

@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""

    if request.method == 'POST':
        text = request.form['message']
        test = vectorizer.transform([text])
        result = model.predict(test)[0]

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
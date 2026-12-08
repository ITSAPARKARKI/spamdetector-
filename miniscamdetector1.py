import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
df = pd.DataFrame({
    "Message": [
        "Win money now",
        "Claim your free prize",
        "Congratulations you won",
        "Free offer just for you",
        "Are you coming to class",
        "I will meet you tomorrow",
        "Please send me the notes",
        "Let's study together",
        "Are you free today",
        "See you at school"
    ],

    "Category": [
        "Spam", "Spam", "Spam", "Spam",
        "Not Spam", "Not Spam", "Not Spam",
        "Not Spam", "Not Spam", "Not Spam"
    ]
})

x = df["Message"]
y = df["Category"]

vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(x)

model = MultinomialNB()
model.fit(X_vectorized,y)
while True:
    user_input = input("Enter your message: (or quit to exit)")
    if user_input.lower() == "exit":
        break
    message_v = vectorizer.transform([user_input])
    prediction = model.predict(message_v)
    print("Prediction :",prediction[0])
import joblib

vectorizer = joblib.load('vectorizer.pkl')
model = joblib.load('model.pkl')

text = input('Paste a headline or article: ')
prob = model.predict_proba(vectorizer.transform([text]))[0]

print('Probability label 0:', round(prob[0], 3))
print('Probability label 1:', round(prob[1], 3))
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('WELFake_Dataset.csv')
df = df.drop(columns=['Unnamed: 0'])
df = df.dropna(subset=['title', 'text'])
df['content'] = df['title'] + ' ' + df['text']

_, X_test, _, y_test = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

vectorizer = joblib.load('vectorizer.pkl')
model = joblib.load('model.pkl')

y_pred = model.predict(vectorizer.transform(X_test))

print('Accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
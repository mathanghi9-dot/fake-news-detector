import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv('WELFake_Dataset.csv')
df = df.drop(columns=['Unnamed: 0'])
df = df.dropna(subset=['title', 'text'])
df['content'] = df['title'] + ' ' + df['text']

X_train, X_test, y_train, y_test = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print('Train rows:', len(X_train))
print('Test rows:', len(X_test))
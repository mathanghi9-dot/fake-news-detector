import streamlit as st
import joblib

vectorizer = joblib.load('vectorizer.pkl')
model = joblib.load('model.pkl')

st.title('Fake News Credibility Detector')
st.write('Paste a headline or article below.')

text = st.text_area('Your text')

MAX_CHARS = 10000

if st.button('Check'):
    clean = text.strip()
    if clean == '':
        st.warning('Please enter some text.')
    elif len(clean) > MAX_CHARS:
        st.warning(f'Text is too long. Please keep it under {MAX_CHARS} characters.')
    else:
        prob = model.predict_proba(vectorizer.transform([clean]))[0]
        if prob[1] >= 0.5:
            st.success(f'Likely real ({prob[1]:.1%} confidence)')
        else:
            st.error(f'Likely fake ({prob[0]:.1%} confidence)')
        st.caption('This is a statistical estimate from patterns in older training data. It does not verify facts.')
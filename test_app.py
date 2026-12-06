import joblib

vectorizer = joblib.load('vectorizer.pkl')
model = joblib.load('model.pkl')


def predict(text):
    prob = model.predict_proba(vectorizer.transform([text]))[0]
    return prob


def test_output_is_two_probabilities():
    prob = predict('Scientists publish new study on climate change')
    assert len(prob) == 2


def test_probabilities_sum_to_one():
    prob = predict('Scientists publish new study on climate change')
    assert abs(sum(prob) - 1.0) < 1e-6


def test_empty_input_does_not_crash():
    prob = predict('')
    assert len(prob) == 2

def test_whitespace_only_input_does_not_crash():
    prob = predict('     ')
    assert len(prob) == 2


def test_very_long_input_does_not_crash():
    prob = predict('breaking news ' * 50000)
    assert len(prob) == 2    
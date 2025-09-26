from flask import Flask, render_template, request
import pandas as pd
import string
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

# ----------------- Data Loading and Preprocessing ----------------- #
data_fake = pd.read_csv('Fake.csv')
data_true = pd.read_csv('True.csv')

data_fake['class'] = 0
data_true['class'] = 1

# Prepare manual testing set
data_fake_manual_testing = data_fake.tail(10)
data_fake = data_fake.iloc[:-10, :]
data_true_manual_testing = data_true.tail(10)
data_true = data_true.iloc[:-10, :]

# Merge datasets
data_merge = pd.concat([data_fake, data_true], axis=0)
data = data_merge.drop(['title', 'subject', 'date'], axis=1)
data = data.sample(frac=1).reset_index(drop=True)

# ----------------- Text Cleaning Function ----------------- #
def wordopt(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r"\W", " ", text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

data['text'] = data['text'].apply(wordopt)

# ----------------- Feature Extraction ----------------- #
x = data['text']
y = data['class']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# ----------------- Model Training ----------------- #
LR = LogisticRegression()
LR.fit(xv_train, y_train)

DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)

# ----------------- Prediction Function ----------------- #
def output_label(n):
    return "Fake News" if n == 0 else "Real News"

def predict_news(news):
    processed_news = wordopt(news)
    vectorized_news = vectorization.transform([processed_news])
    pred_LR = LR.predict(vectorized_news)[0]
    pred_DT = DT.predict(vectorized_news)[0]
    return output_label(pred_LR), output_label(pred_DT)

# ----------------- Flask Routes ----------------- #
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        news = request.form['news']
        lr_pred, dt_pred = predict_news(news)
        return render_template('index.html', news=news, lr_pred=lr_pred, dt_pred=dt_pred)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

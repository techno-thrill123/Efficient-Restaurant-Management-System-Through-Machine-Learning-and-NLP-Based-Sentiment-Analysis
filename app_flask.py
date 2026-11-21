from flask import Flask, render_template, request
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re
import pandas as pd
import os

#### New Modification

import  re
import nltk
import string
import seaborn as sns
import numpy as np
import pandas as pd
from io import BytesIO
from sklearn.metrics import classification_report
import speech_recognition as sr
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer


app = Flask(__name__)

# Load Model & CountVectorizer using joblib
Model = joblib.load('model.pkl')
CV = joblib.load('cv.pkl')


from joblib import load

loaded_pipe = load('Model_Sentm.joblib')

##### NEW MODIFICATION

def categorize(text):
    
    food_words = ["tasty", "yummy", "restaurant", "dining", "cuisine", "food", "menu", "delicious", "clean",
                  "fresh", "flavorful", "appetizing", "mouthwatering", "savory", "homemade", "organic",
                  "local", "authentic", "gourmet", "spicy"]

    service_words = ["friendly", "attentive", "efficient", "prompt", "helpful", "service", "experience",
                     "professional", "courteous", "welcoming", "knowledgeable", "responsive", "accommodating",
                     "pleasant", "polite", "excellent", "satisfactory", "timely", "stellar"]

    accommodation_words = ["hotel", "resort", "lodging", "suite", "accommodation", "room", "clean", "comfortable",
                           "cozy", "spacious", "luxurious", "modern", "well-maintained", "tidy", "relaxing",
                           "scenic", "convenient", "affordable", "elegant", "tranquil"]

    category = []

    food_count = sum(text.lower().count(word) for word in food_words)
    service_count = sum(text.lower().count(word) for word in service_words)
    accommodation_count = sum(text.lower().count(word) for word in accommodation_words)

    # Calculate total count
    total_count = food_count + service_count + accommodation_count

    # Check if total_count is zero
    if total_count == 0:
        # Handle the case when there are no occurrences of any word
        return "No Sentiment Detected"

    # Calculate weights only if total_count is non-zero
    food_weight = food_count / total_count
    service_weight = service_count / total_count
    accommodation_weight = accommodation_count / total_count

    # Determine sentiment category based on weights
    if food_weight > service_weight and food_weight > accommodation_weight:
        category = "Food Sentiment"
        
    elif service_weight > food_weight and service_weight > accommodation_weight:
        category = "Customer Service Sentiment"
        
    else:
        category = "Accommodation Sentiment"
        
    return category


stop_words = stopwords.words('english')
more_stopwords = ['u', 'im', 'c']
stop_words = stop_words + more_stopwords

stemmer = nltk.SnowballStemmer("english")

def preprocess_data(text):
    # Clean puntuation, urls, and so on
    text = clean_text(text)
    # Remove stopwords and Stemm all the words in the sentence
    text = ' '.join(stemmer.stem(word) for word in text.split(' ') if word not in stop_words)

    return text

def clean_text(text):
    '''Make text lowercase, remove text in square brackets,remove links,remove punctuation
    and remove words containing numbers.'''
    text = str(text).lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub(
        'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', 
        '', 
        text
    )
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    
    return text


def single_prediction(text_input):
    print("I am in single prediction")
    
    if text_input == None:
            return "NO text Input to process"
    
    text_input = preprocess_data(text_input)
    
    # Preprocess the text input using the CountVectorizer and TfidfTransformer
    text_input_processed = loaded_pipe.named_steps['bow'].transform([text_input])
    text_input_processed = loaded_pipe.named_steps['tfid'].transform(text_input_processed)

    # Get the XGBClassifier model from the pipeline
    rf = loaded_pipe.named_steps['model']
    
    classes = {0:"Negative", 1:"Neutral", 2:"Positive"}
    # Make a prediction on the preprocessed text input
    prediction = rf.predict(text_input_processed)
    print("text_input_processedtext_input_processedtext_input_processedtext_input_processed", text_input_processed)
    print("text_input_processedtext_input_processedtext_input_processed", type(text_input_processed))
    prediction = int(prediction)
    print("prediction value is :", prediction)
    pred = classes[prediction]
    print("PRED IS", pred)
    category_ = categorize(text_input)
    return pred, category_














spwords = list(ENGLISH_STOP_WORDS)
spwords.remove('not')
spwords.remove('no')  

def cleaning_dataset(doc):
    doc = doc.lower()
    doc = re.sub('[^a-z ]', '', doc)
    doc = doc.split()
    new_doc = ''
    for word in doc:
        if word not in spwords:
            new_doc = new_doc + word + ' '
    return new_doc.strip() 

def prediction(corpus):
    corpus_new = list(map(cleaning_dataset, [corpus]))
    X_test = CV.transform(corpus_new).toarray()
    prediction = Model.predict(X_test)
    return prediction

def predict_from_csv(file_path):
    print("IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII MMMMMMMMMMMMMMMMMMMMMMMMMMM HEEEEEEEEEEEEEEEERRRRREEEEEEEE")
    predictions = {'positive': 0, 'negative': 0, 'neutral': 0}
    positive_count = 0
    negative_count = 0
    neutral_count = 0
    
    # Read the CSV file into a DataFrame
    df = pd.read_excel(file_path)
    print(df)
    
    # Assuming the text data is in a column named 'text'
    for index, row in df.iterrows():
        prediction_result, category_ = single_prediction(row['text'])
        if prediction_result == "Positive":
            positive_count +=1 
        elif prediction_result == "Negative":
            negative_count +=1
        else:
            neutral_count +=1

    predictions['positive'] = positive_count
    predictions['negative'] = negative_count 
    predictions['neutral'] = neutral_count

    return predictions
    

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Your code for handling POST requests goes here
        review_text = request.form['review']
       
        if review_text == "":
            csv_prediction = {}
            if 'csv_file' in request.files:
                csv_file = request.files['csv_file']
                if csv_file.filename != '':
                    os.makedirs('uploads', exist_ok=True)
                    file_path = os.path.join('uploads', csv_file.filename)
                    csv_file.save(file_path)
                    csv_prediction = predict_from_csv(file_path)
            print(csv_prediction)
            return render_template('csvchart.html', csv_prediction=csv_prediction)
        else:
            predict_result, category_ = single_prediction(review_text)
            if predict_result == "Negative":
                return render_template('negativeresult.html',  category_=category_)
            elif predict_result == "Positive":
                return render_template('positiveresult.html', category_=category_)
            else:
                return render_template('neutralresult.html', category_=category_)

    


    return render_template('index.html')
@app.route('/uploadCSV')
def upload_CSV():
    csv_prediction = {}
    if 'csv_file' in request.files:
        csv_file = request.files['csv_file']
        if csv_file.filename != '':
            os.makedirs('uploads', exist_ok=True)
            file_path = os.path.join('uploads', csv_file.filename)
            csv_file.save(file_path)
            csv_prediction = predict_from_csv(file_path)
    print(csv_prediction)
    return render_template('csvchart.html', csv_prediction=csv_prediction)

@app.route('/metrics')
def metrics():
    return render_template('metrics.html')

if __name__ == '__main__':
    app.run(debug=True, port=3000)

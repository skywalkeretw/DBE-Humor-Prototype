from flask import Flask, render_template, request, escape
import json
import tensorflow as tf
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import sys
import logging

app = Flask(__name__)
app.logger.setLevel(logging.INFO)

vocab_size = 10000
embedding_dim = 16
max_length = 100
trunc_type = 'post'
padding_type = 'post'
MAX_INPUT_LENGTH = 500

def isFunnyTxt(prediction):
    """
    Convert prediction to human-readable text.
    
    Args:
        prediction: Model prediction output
        
    Returns:
        str: Human-readable prediction result
    """
    try:
        ret = ""
        if len(prediction) > 1:
            for v in enumerate(prediction):
                if v[1] > 0.5:
                    ret = f"is funny {v[1]*100:.2f}%"
                else:
                    ret = f"is not funny {(1-v[1])*100:.2f}%"
        else:
            if prediction > 0.5:
                ret = "is funny"
            else:
                ret = "is not funny"
        
        return ret
    except Exception as e:
        app.logger.error(f'Error in isFunnyTxt: {e}')
        return "Error processing prediction"


# http://localhost:8082/isfunny/My%20IQ%20test%20results%20came%20back.%20They%20were%20negative.
# endpoint to check if a joke passed is funny or not
@app.route("/isfunny/<joke>")
def is_joke(joke):
    """
    API endpoint to check if a joke is funny.
    
    Args:
        joke: The joke text to analyze
        
    Returns:
        str: Joke with prediction result
    """
    try:
        # Validate input
        if not joke or not joke.strip():
            return "Error: Empty joke provided", 400
        
        if len(joke) > MAX_INPUT_LENGTH:
            return f"Error: Input too long (max {MAX_INPUT_LENGTH} characters)", 400
        
        # Sanitize input
        joke = escape(joke)
        
        sentence = [joke]
        sequences = tokenizer.texts_to_sequences(sentence)
        padded = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
        
        prediction = model.predict(padded)
        isFunny = isFunnyTxt(prediction)
        
        return f"{joke} : {isFunny}"
    
    except Exception as e:
        app.logger.error(f'Error in is_joke endpoint: {e}')
        return "Error processing request", 500


@app.route('/', methods=['GET', 'POST'])
@app.route('/home', methods=['GET', 'POST'])
def home():
    """
    Home page with form for joke submission.
    
    Returns:
        Rendered template with results or error message
    """
    isFunny = ""
    joke = ""
    percentage = ""
    error = None

    if request.method == 'POST':
        try:
            joke = request.form.get('joke', '').strip()
            
            # Validate input
            if not joke:
                error = 'Please enter some text'
                return render_template('index.html', joke=joke, isFunny=isFunny, percentage=percentage, error=error)
            
            if len(joke) > MAX_INPUT_LENGTH:
                error = f'Input too long (max {MAX_INPUT_LENGTH} characters)'
                return render_template('index.html', joke=joke, isFunny=isFunny, percentage=percentage, error=error)
            
            # Sanitize input
            joke = escape(joke)
            
            sentence = [joke]
            sequences = tokenizer.texts_to_sequences(sentence)
            padded = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)
            
            prediction = model.predict(padded)
            percentage = prediction[0][0] * 100
            isFunny = isFunnyTxt(prediction)
            
        except Exception as e:
            app.logger.error(f'Error processing joke: {e}')
            error = 'Error processing request. Please try again.'
    
    return render_template('index.html', joke=joke, isFunny=isFunny, percentage=percentage, error=error)


if __name__ == '__main__':
    try:
        global model
        app.logger.info('Loading model...')
        model = tf.keras.models.load_model('joke')
        app.logger.info('Model loaded successfully')

        global tokenizer
        app.logger.info('Loading tokenizer...')
        with open('tokenizer.pickle', 'rb') as handle:
            tokenizer = pickle.load(handle)
        app.logger.info('Tokenizer loaded successfully')
        
    except FileNotFoundError as e:
        app.logger.error(f'Model or tokenizer file not found: {e}')
        sys.exit(1)
    except Exception as e:
        app.logger.error(f'Error loading model or tokenizer: {e}')
        sys.exit(1)

    app.run(debug=False, host='0.0.0.0', port=8080)

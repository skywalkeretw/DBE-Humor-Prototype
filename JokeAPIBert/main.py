from flask import Flask, render_template, request, escape

import json, math, random
import sys
import logging

import pandas as pd
import numpy as np

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text

import pyjokes


#-------------------------------------------

# Configure Flask Server Framework
app = Flask(__name__)
app.logger.setLevel(logging.INFO)

vocab_size = 10000
embedding_dim = 16
max_length = 100
trunc_type = 'post'
padding_type = 'post'
MAX_INPUT_LENGTH = 500

def getAnswer(percentage):
    """
    Get a random comment and emoji based on the prediction percentage.
    
    Args:
        percentage: Prediction percentage (0-100)
        
    Returns:
        tuple: (comment, emoji)
    """
    try:
        # rounds number up to the next 10 step e.g 0.1 -> 10, 33 -> 40, 91 -> 100
        answer = answers[str(int(math.ceil(percentage / 10.0)) * 10)]
        # Get a random emoji and comment
        comment = random.choice(answer['comments'])
        emoji = random.choice(answer["emojis"])
        return comment, emoji
    except (KeyError, IndexError) as e:
        app.logger.error(f'Error getting answer: {e}')
        return "Interesting!", "🤔"

# home / root function that is called when Page is loaded or a sentence is checked
@app.route('/', methods=['GET', 'POST'])
@app.route('/home', methods=['GET', 'POST'])
def home():
    """
    Home page with form for joke submission.
    
    Returns:
        Rendered template with results or error message
    """
    joke = ""
    percentage = ""
    comment = ""
    emoji = ""
    error = None
    
    if request.method == 'POST':
        try:
            joke = request.form.get('joke', '').strip()
            
            # Validate input
            if not joke:
                error = 'Please enter some text'
                return render_template('index.html', joke=joke, percentage=percentage, 
                                     comment=comment, emoji=emoji, error=error)
            
            if len(joke) > MAX_INPUT_LENGTH:
                error = f'Input too long (max {MAX_INPUT_LENGTH} characters)'
                return render_template('index.html', joke=joke, percentage=percentage, 
                                     comment=comment, emoji=emoji, error=error)
            
            # Sanitize input
            joke = escape(joke)
            
            sentence = [joke]
            prediction = tf.sigmoid(model(tf.constant(sentence))).numpy()[0][0].item()
            percentage = prediction * 100
            comment, emoji = getAnswer(percentage) 
            percentage = round(percentage, 1)
            
        except Exception as e:
            app.logger.error(f'Error processing joke: {e}')
            error = 'Error processing request. Please try again.'
    
    # Template generation for flask pass specify the name of the template variable and its data 'varname=data' e.g joke=joke
    return render_template('index.html', joke=joke, percentage=percentage, 
                         comment=comment, emoji=emoji, error=error)

@app.route('/joke', methods=['GET', 'POST'])
def joke():
    """
    Generate a random joke using pyjokes library.
    
    Returns:
        Rendered template with random joke
    """
    try:
        joke = pyjokes.get_joke(language='en', category='all')
    except Exception as e:
        app.logger.error(f'Error getting random joke: {e}')
        joke = "Why did the programmer quit his job? Because he didn't get arrays!"
    
    # Template generation for flask pass specify the name of the template variable and its data 'varname=data' e.g joke=joke
    return render_template('joke.html', joke=joke)

if __name__ == '__main__':
    from waitress import serve
    
    try:
        global model
        # Load Trained Model
        app.logger.info('Loading model...')
        model = tf.saved_model.load('/model')
        app.logger.info('Model loaded successfully')
        
        global answers
        app.logger.info('Loading answers configuration...')
        with open('answers.json') as json_file:
            answers = json.load(json_file)
        app.logger.info('Answers loaded successfully')
        
    except FileNotFoundError as e:
        app.logger.error(f'Model or answers file not found: {e}')
        sys.exit(1)
    except Exception as e:
        app.logger.error(f'Error loading model or answers: {e}')
        sys.exit(1)

    # Run Server on Port 8080
    serve(app, host="0.0.0.0", port=8080)
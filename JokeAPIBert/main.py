from flask import Flask, render_template, request, escape, current_app

import json, math, random
import sys
import logging

import pandas as pd
import numpy as np

import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text

import pyjokes
from config import config


class ModelService:
    """Service class to handle BERT model and answers operations."""
    
    def __init__(self, model_path, answers_path):
        """
        Initialize the model service.
        
        Args:
            model_path: Path to the trained BERT model
            answers_path: Path to the answers JSON file
        """
        self.model = tf.saved_model.load(model_path)
        with open(answers_path) as json_file:
            self.answers = json.load(json_file)
    
    def predict(self, text):
        """
        Predict if text is funny using BERT model.
        
        Args:
            text: Input text to analyze
            
        Returns:
            float: Prediction probability
        """
        prediction = tf.sigmoid(self.model(tf.constant([text]))).numpy()[0][0].item()
        return prediction
    
    def get_answer(self, percentage):
        """
        Get a random comment and emoji based on the prediction percentage.
        
        Args:
            percentage: Prediction percentage (0-100)
            
        Returns:
            tuple: (comment, emoji)
        """
        try:
            # rounds number up to the next 10 step e.g 0.1 -> 10, 33 -> 40, 91 -> 100
            answer = self.answers[str(int(math.ceil(percentage / 10.0)) * 10)]
            # Get a random emoji and comment
            comment = random.choice(answer['comments'])
            emoji = random.choice(answer["emojis"])
            return comment, emoji
        except (KeyError, IndexError) as e:
            current_app.logger.error(f'Error getting answer: {e}')
            return "Interesting!", "🤔"


def create_app(model_path=None, answers_path=None):
    """
    Application factory function.
    
    Args:
        model_path: Path to the trained BERT model (defaults to config.MODEL_PATH)
        answers_path: Path to the answers JSON file (defaults to config.ANSWERS_PATH)
        
    Returns:
        Flask: Configured Flask application
    """
    app = Flask(__name__)
    app.logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Use config defaults if not provided
    model_path = model_path or config.MODEL_PATH
    answers_path = answers_path or config.ANSWERS_PATH
    
    # Initialize model service and attach to app context
    try:
        app.logger.info('Loading model and answers...')
        app.model_service = ModelService(model_path, answers_path)
        app.logger.info('Model and answers loaded successfully')
    except FileNotFoundError as e:
        app.logger.error(f'Model or answers file not found: {e}')
        raise
    except Exception as e:
        app.logger.error(f'Error loading model or answers: {e}')
        raise
    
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
                
                if len(joke) > config.MAX_INPUT_LENGTH:
                    error = f'Input too long (max {config.MAX_INPUT_LENGTH} characters)'
                    return render_template('index.html', joke=joke, percentage=percentage, 
                                         comment=comment, emoji=emoji, error=error)
                
                # Sanitize input
                joke = escape(joke)
                
                prediction = current_app.model_service.predict(joke)
                percentage = prediction * 100
                comment, emoji = current_app.model_service.get_answer(percentage) 
                percentage = round(percentage, 1)
                
            except Exception as e:
                current_app.logger.error(f'Error processing joke: {e}')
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
            current_app.logger.error(f'Error getting random joke: {e}')
            joke = "Why did the programmer quit his job? Because he didn't get arrays!"
        
        # Template generation for flask pass specify the name of the template variable and its data 'varname=data' e.g joke=joke
        return render_template('joke.html', joke=joke)
    
    return app


if __name__ == '__main__':
    from waitress import serve
    
    try:
        app = create_app()
        # Run Server with configuration
        serve(app, host=config.HOST, port=config.PORT)
    except Exception as e:
        print(f'Failed to start application: {e}')
        sys.exit(1)

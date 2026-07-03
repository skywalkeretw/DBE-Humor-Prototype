from flask import Flask, render_template, request, escape, current_app
import json
import tensorflow as tf
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import sys
import logging
from config import config


class ModelService:
    """Service class to handle model and tokenizer operations."""
    
    def __init__(self, model_path, tokenizer_path):
        """
        Initialize the model service.
        
        Args:
            model_path: Path to the trained model
            tokenizer_path: Path to the tokenizer pickle file
        """
        self.model = tf.keras.models.load_model(model_path)
        with open(tokenizer_path, 'rb') as handle:
            self.tokenizer = pickle.load(handle)
    
    def predict(self, text):
        """
        Predict if text is funny.
        
        Args:
            text: Input text to analyze
            
        Returns:
            numpy array: Prediction result
        """
        sequences = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(sequences, maxlen=config.MAX_LENGTH, 
                             padding=config.PADDING_TYPE, truncating=config.TRUNC_TYPE)
        return self.model.predict(padded)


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
        current_app.logger.error(f'Error in isFunnyTxt: {e}')
        return "Error processing prediction"


def create_app(model_path=None, tokenizer_path=None):
    """
    Application factory function.
    
    Args:
        model_path: Path to the trained model (defaults to config.MODEL_PATH)
        tokenizer_path: Path to the tokenizer pickle file (defaults to config.TOKENIZER_PATH)
        
    Returns:
        Flask: Configured Flask application
    """
    app = Flask(__name__)
    app.logger.setLevel(getattr(logging, config.LOG_LEVEL))
    
    # Use config defaults if not provided
    model_path = model_path or config.MODEL_PATH
    tokenizer_path = tokenizer_path or config.TOKENIZER_PATH
    
    # Initialize model service and attach to app context
    try:
        app.logger.info('Loading model and tokenizer...')
        app.model_service = ModelService(model_path, tokenizer_path)
        app.logger.info('Model and tokenizer loaded successfully')
    except FileNotFoundError as e:
        app.logger.error(f'Model or tokenizer file not found: {e}')
        raise
    except Exception as e:
        app.logger.error(f'Error loading model or tokenizer: {e}')
        raise
    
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
            
            if len(joke) > config.MAX_INPUT_LENGTH:
                return f"Error: Input too long (max {config.MAX_INPUT_LENGTH} characters)", 400
            
            # Sanitize input
            joke = escape(joke)
            
            prediction = current_app.model_service.predict(joke)
            isFunny = isFunnyTxt(prediction)
            
            return f"{joke} : {isFunny}"
        
        except Exception as e:
            current_app.logger.error(f'Error in is_joke endpoint: {e}')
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
                    return render_template('index.html', joke=joke, isFunny=isFunny, 
                                         percentage=percentage, error=error)
                
                if len(joke) > config.MAX_INPUT_LENGTH:
                    error = f'Input too long (max {config.MAX_INPUT_LENGTH} characters)'
                    return render_template('index.html', joke=joke, isFunny=isFunny, 
                                         percentage=percentage, error=error)
                
                # Sanitize input
                joke = escape(joke)
                
                prediction = current_app.model_service.predict(joke)
                percentage = prediction[0][0] * 100
                isFunny = isFunnyTxt(prediction)
                
            except Exception as e:
                current_app.logger.error(f'Error processing joke: {e}')
                error = 'Error processing request. Please try again.'
        
        return render_template('index.html', joke=joke, isFunny=isFunny, 
                             percentage=percentage, error=error)
    
    return app


if __name__ == '__main__':
    try:
        app = create_app()
        app.run(debug=config.DEBUG, host=config.HOST, port=config.PORT)
    except Exception as e:
        print(f'Failed to start application: {e}')
        sys.exit(1)
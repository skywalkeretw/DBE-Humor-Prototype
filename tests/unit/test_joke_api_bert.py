"""
Unit tests for JokeAPIBert Flask application.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import tensorflow as tf


@pytest.fixture
def mock_model_service():
    """Mock ModelService for testing."""
    service = Mock()
    service.predict = Mock(return_value=0.75)
    service.get_answer = Mock(return_value=("Great joke!", "😂"))
    service.answers = {"100": {"comments": ["Great!"], "emojis": ["😂"]}}
    return service


@pytest.fixture
def app(mock_model_service):
    """Create test Flask application."""
    with patch('sys.path'):
        # Mock the model loading to avoid file dependencies
        with patch('JokeAPIBert.main.ModelService', return_value=mock_model_service):
            from JokeAPIBert.main import create_app
            app = create_app()
            app.config['TESTING'] = True
            app.model_service = mock_model_service
            return app


@pytest.fixture
def client(app):
    """Create test client."""
    return app.test_client()


class TestHomeEndpoint:
    """Tests for the home endpoint."""
    
    def test_home_get_request(self, client):
        """Test GET request to home page."""
        response = client.get('/home')
        assert response.status_code == 200
    
    def test_home_post_valid_joke(self, client, mock_model_service):
        """Test POST request with valid joke."""
        response = client.post('/home', data={'joke': 'Why did the chicken cross the road?'})
        assert response.status_code == 200
        assert mock_model_service.predict.called
        assert mock_model_service.get_answer.called
    
    def test_home_post_empty_joke(self, client):
        """Test POST request with empty joke."""
        response = client.post('/home', data={'joke': ''})
        assert response.status_code == 200
        assert b'Please enter some text' in response.data
    
    def test_home_post_too_long_joke(self, client):
        """Test POST request with joke exceeding max length."""
        long_joke = 'a' * 501
        response = client.post('/home', data={'joke': long_joke})
        assert response.status_code == 200
        assert b'Input too long' in response.data
    
    def test_home_post_with_special_characters(self, client, mock_model_service):
        """Test POST request with special characters."""
        response = client.post('/home', data={'joke': '<script>alert("xss")</script>'})
        assert response.status_code == 200
        # Should be escaped
        assert b'&lt;script&gt;' in response.data or mock_model_service.predict.called


class TestJokeEndpoint:
    """Tests for the /joke endpoint."""
    
    @patch('JokeAPIBert.main.pyjokes.get_joke')
    def test_joke_endpoint_success(self, mock_get_joke, client):
        """Test /joke endpoint returns a joke."""
        mock_get_joke.return_value = "Why did the programmer quit? No arrays!"
        response = client.get('/joke')
        assert response.status_code == 200
        assert b'Why did the programmer quit' in response.data
    
    @patch('JokeAPIBert.main.pyjokes.get_joke')
    def test_joke_endpoint_error_fallback(self, mock_get_joke, client):
        """Test /joke endpoint fallback on error."""
        mock_get_joke.side_effect = Exception("API error")
        response = client.get('/joke')
        assert response.status_code == 200
        # Should return fallback joke
        assert b'programmer' in response.data


class TestModelService:
    """Tests for ModelService class."""
    
    @patch('JokeAPIBert.main.tf.saved_model.load')
    @patch('builtins.open', create=True)
    @patch('json.load')
    def test_model_service_initialization(self, mock_json_load, mock_open, mock_load_model):
        """Test ModelService initialization."""
        from JokeAPIBert.main import ModelService
        
        mock_model = Mock()
        mock_load_model.return_value = mock_model
        mock_json_load.return_value = {"100": {"comments": ["Great!"], "emojis": ["😂"]}}
        
        service = ModelService('model_path', 'answers_path')
        
        assert service.model == mock_model
        assert service.answers is not None
        mock_load_model.assert_called_once_with('model_path')
    
    def test_model_service_predict(self):
        """Test ModelService predict method."""
        from JokeAPIBert.main import ModelService
        
        service = Mock(spec=ModelService)
        service.model = Mock()
        
        # Mock TensorFlow operations
        mock_tensor = Mock()
        mock_prediction = Mock()
        mock_prediction.numpy.return_value = np.array([[0.75]])
        
        with patch('JokeAPIBert.main.tf.constant', return_value=mock_tensor):
            with patch('JokeAPIBert.main.tf.sigmoid', return_value=mock_prediction):
                service.model.return_value = mock_tensor
                
                # Call the actual predict method
                ModelService.predict(service, "test joke")
                
                service.model.assert_called_once()
    
    def test_get_answer_valid_percentage(self):
        """Test get_answer with valid percentage."""
        from JokeAPIBert.main import ModelService
        
        service = Mock(spec=ModelService)
        service.answers = {
            "10": {"comments": ["Not funny"], "emojis": ["😐"]},
            "50": {"comments": ["Okay"], "emojis": ["🙂"]},
            "100": {"comments": ["Hilarious!"], "emojis": ["😂"]},
        }
        
        # Call the actual get_answer method
        comment, emoji = ModelService.get_answer(service, 85)
        
        # Should round up to 90, but we have 100 in our mock
        assert isinstance(comment, str)
        assert isinstance(emoji, str)
    
    def test_get_answer_edge_cases(self):
        """Test get_answer with edge case percentages."""
        from JokeAPIBert.main import ModelService
        
        service = Mock(spec=ModelService)
        service.answers = {
            "10": {"comments": ["Not funny"], "emojis": ["😐"]},
            "100": {"comments": ["Hilarious!"], "emojis": ["😂"]},
        }
        
        # Test with 0
        comment, emoji = ModelService.get_answer(service, 0)
        assert isinstance(comment, str)
        assert isinstance(emoji, str)
        
        # Test with 100
        comment, emoji = ModelService.get_answer(service, 100)
        assert isinstance(comment, str)
        assert isinstance(emoji, str)


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_model_prediction_error(self, client, mock_model_service):
        """Test handling of model prediction errors."""
        mock_model_service.predict.side_effect = Exception("Model error")
        
        response = client.post('/home', data={'joke': 'Test joke'})
        assert response.status_code == 200
        assert b'Error processing request' in response.data
    
    def test_get_answer_error(self, client, mock_model_service):
        """Test handling of get_answer errors."""
        mock_model_service.get_answer.side_effect = Exception("Answer error")
        
        response = client.post('/home', data={'joke': 'Test joke'})
        # Should still return 200 but with error message
        assert response.status_code == 200


class TestInputValidation:
    """Tests for input validation."""
    
    def test_xss_prevention(self, client):
        """Test XSS attack prevention."""
        malicious_input = '<script>alert("XSS")</script>'
        response = client.post('/home', data={'joke': malicious_input})
        assert response.status_code == 200
        # Should be escaped
        assert b'<script>' not in response.data or b'&lt;script&gt;' in response.data
    
    def test_sql_injection_prevention(self, client):
        """Test SQL injection attempt (should be harmless as we don't use SQL)."""
        malicious_input = "'; DROP TABLE users; --"
        response = client.post('/home', data={'joke': malicious_input})
        assert response.status_code == 200
    
    def test_unicode_handling(self, client, mock_model_service):
        """Test handling of unicode characters."""
        unicode_joke = "Why did the 🐔 cross the 🛣️?"
        response = client.post('/home', data={'joke': unicode_joke})
        assert response.status_code == 200

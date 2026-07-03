"""
Unit tests for JokeAPI Flask application.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np


@pytest.fixture
def mock_model_service():
    """Mock ModelService for testing."""
    service = Mock()
    service.predict = Mock(return_value=np.array([[0.75]]))
    return service


@pytest.fixture
def app(mock_model_service):
    """Create test Flask application."""
    with patch('sys.path'):
        # Mock the model loading to avoid file dependencies
        with patch('JokeAPI.main.ModelService', return_value=mock_model_service):
            from JokeAPI.main import create_app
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


class TestIsFunnyEndpoint:
    """Tests for the /isfunny/<joke> endpoint."""
    
    def test_isfunny_valid_joke(self, client, mock_model_service):
        """Test /isfunny endpoint with valid joke."""
        response = client.get('/isfunny/Why%20did%20the%20chicken%20cross%20the%20road')
        assert response.status_code == 200
        assert mock_model_service.predict.called
    
    def test_isfunny_empty_joke(self, client):
        """Test /isfunny endpoint with empty joke."""
        response = client.get('/isfunny/')
        # Should return 404 as route doesn't match
        assert response.status_code == 404
    
    def test_isfunny_too_long_joke(self, client):
        """Test /isfunny endpoint with joke exceeding max length."""
        long_joke = 'a' * 501
        response = client.get(f'/isfunny/{long_joke}')
        assert response.status_code == 400
        assert b'Input too long' in response.data


class TestIsFunnyTxtFunction:
    """Tests for the isFunnyTxt helper function."""
    
    def test_isfunnytxt_high_prediction(self, app):
        """Test isFunnyTxt with high prediction value."""
        from JokeAPI.main import isFunnyTxt
        with app.app_context():
            result = isFunnyTxt(np.array([[0.85]]))
            assert 'funny' in result.lower()
    
    def test_isfunnytxt_low_prediction(self, app):
        """Test isFunnyTxt with low prediction value."""
        from JokeAPI.main import isFunnyTxt
        with app.app_context():
            result = isFunnyTxt(np.array([[0.15]]))
            assert 'not funny' in result.lower()
    
    def test_isfunnytxt_edge_case(self, app):
        """Test isFunnyTxt with edge case value."""
        from JokeAPI.main import isFunnyTxt
        with app.app_context():
            result = isFunnyTxt(np.array([[0.5]]))
            assert isinstance(result, str)


class TestModelService:
    """Tests for ModelService class."""
    
    @patch('JokeAPI.main.tf.keras.models.load_model')
    @patch('builtins.open', create=True)
    @patch('pickle.load')
    def test_model_service_initialization(self, mock_pickle, mock_open, mock_load_model):
        """Test ModelService initialization."""
        from JokeAPI.main import ModelService
        
        mock_model = Mock()
        mock_load_model.return_value = mock_model
        mock_pickle.return_value = Mock()
        
        service = ModelService('model_path', 'tokenizer_path')
        
        assert service.model == mock_model
        assert service.tokenizer is not None
        mock_load_model.assert_called_once_with('model_path')
    
    @patch('JokeAPI.main.pad_sequences')
    def test_model_service_predict(self, mock_pad_sequences):
        """Test ModelService predict method."""
        from JokeAPI.main import ModelService
        
        service = Mock(spec=ModelService)
        service.model = Mock()
        service.tokenizer = Mock()
        service.tokenizer.texts_to_sequences = Mock(return_value=[[1, 2, 3]])
        service.model.predict = Mock(return_value=np.array([[0.75]]))
        
        mock_pad_sequences.return_value = np.array([[1, 2, 3, 0, 0]])
        
        # Call the actual predict method
        from JokeAPI.main import ModelService
        ModelService.predict(service, "test joke")
        
        service.tokenizer.texts_to_sequences.assert_called_once()
        service.model.predict.assert_called_once()


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_model_prediction_error(self, client, mock_model_service):
        """Test handling of model prediction errors."""
        mock_model_service.predict.side_effect = Exception("Model error")
        
        response = client.post('/home', data={'joke': 'Test joke'})
        assert response.status_code == 200
        assert b'Error processing request' in response.data
    
    def test_isfunny_prediction_error(self, client, mock_model_service):
        """Test handling of prediction errors in /isfunny endpoint."""
        mock_model_service.predict.side_effect = Exception("Model error")
        
        response = client.get('/isfunny/test%20joke')
        assert response.status_code == 500
        assert b'Error processing request' in response.data

"""
Configuration management for JokeAPIBert.
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """Application configuration with environment variable support."""
    
    # Server settings
    HOST: str = os.getenv('HOST', '0.0.0.0')
    PORT: int = int(os.getenv('PORT', '8080'))
    DEBUG: bool = os.getenv('DEBUG', 'False').lower() == 'true'
    
    # Model settings
    MODEL_PATH: str = os.getenv('MODEL_PATH', '/model')
    ANSWERS_PATH: str = os.getenv('ANSWERS_PATH', 'answers.json')
    
    # ML parameters
    VOCAB_SIZE: int = int(os.getenv('VOCAB_SIZE', '10000'))
    EMBEDDING_DIM: int = int(os.getenv('EMBEDDING_DIM', '16'))
    MAX_LENGTH: int = int(os.getenv('MAX_LENGTH', '100'))
    TRUNC_TYPE: str = os.getenv('TRUNC_TYPE', 'post')
    PADDING_TYPE: str = os.getenv('PADDING_TYPE', 'post')
    
    # Performance settings
    MAX_INPUT_LENGTH: int = int(os.getenv('MAX_INPUT_LENGTH', '500'))
    
    # Logging
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    
    # Environment variables for TensorFlow
    CUDA_VISIBLE_DEVICES: str = os.getenv('CUDA_VISIBLE_DEVICES', '')
    TF_CPP_MIN_LOG_LEVEL: str = os.getenv('TF_CPP_MIN_LOG_LEVEL', '3')
    
    @classmethod
    def validate(cls):
        """
        Validate configuration values.
        
        Returns:
            Config: Validated configuration instance
            
        Raises:
            AssertionError: If configuration is invalid
        """
        config = cls()
        assert 0 < config.PORT < 65536, f"Invalid port: {config.PORT}"
        assert config.VOCAB_SIZE > 0, f"Invalid vocab size: {config.VOCAB_SIZE}"
        assert config.EMBEDDING_DIM > 0, f"Invalid embedding dim: {config.EMBEDDING_DIM}"
        assert config.MAX_LENGTH > 0, f"Invalid max length: {config.MAX_LENGTH}"
        assert config.MAX_INPUT_LENGTH > 0, f"Invalid max input length: {config.MAX_INPUT_LENGTH}"
        return config


# Load and validate configuration
config = Config.validate()

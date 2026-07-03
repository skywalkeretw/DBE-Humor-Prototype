"""
Pytest configuration and fixtures for testing.
"""
import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def sample_jokes():
    """Sample jokes for testing."""
    return [
        "Why did the chicken cross the road? To get to the other side!",
        "What do you call a bear with no teeth? A gummy bear!",
        "Why don't scientists trust atoms? Because they make up everything!",
        "This is a serious statement about politics.",
        "The weather today is quite pleasant.",
    ]


@pytest.fixture
def sample_predictions():
    """Sample prediction values for testing."""
    return {
        "funny": 0.85,
        "not_funny": 0.15,
        "neutral": 0.50,
    }

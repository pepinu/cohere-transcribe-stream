"""Real-time streaming speech recognition with Cohere Transcribe 2 nano (unofficial)."""
from .api import LANGUAGES, SAMPLE_RATE, Model, Stream, StreamConfig, Update, load, transcribe

__all__ = ["LANGUAGES", "SAMPLE_RATE", "Model", "Stream", "StreamConfig", "Update", "load", "transcribe"]
__version__ = "0.1.0"

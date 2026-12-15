"""Remove the phrases Whisper invents when nobody is talking."""

from .core import Finding, Result, clean, clean_text
from .formats import clean_document

__version__ = "0.2.0"
__all__ = ["Finding", "Result", "clean", "clean_document", "clean_text", "__version__"]

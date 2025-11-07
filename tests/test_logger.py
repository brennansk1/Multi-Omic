import pytest
import logging
from src.omiverse.logger import setup_logging

def test_setup_logging_default():
    logger = setup_logging()
    assert logger.name == "omiverse"
    assert logger.level == logging.INFO
    assert len(logger.handlers) == 1
    handler = logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert isinstance(handler.formatter, logging.Formatter)
    assert "%(asctime)s - %(levelname)s - %(message)s" in handler.formatter._fmt

def test_setup_logging_custom_level():
    logger = setup_logging("DEBUG")
    assert logger.level == logging.DEBUG

def test_setup_logging_invalid_level():
    logger = setup_logging("INVALID")
    assert logger.level == logging.INFO  # Defaults to INFO

def test_setup_logging_no_duplicate_handlers():
    logger1 = setup_logging()
    logger2 = setup_logging()
    assert len(logger1.handlers) == 1
    assert len(logger2.handlers) == 1
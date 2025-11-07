import logging
import json
from logging.handlers import RotatingFileHandler

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_entry = {
            'timestamp': self.formatTime(record),
            'level': record.levelname,
            'message': record.getMessage(),
            'logger': record.name
        }
        return json.dumps(log_entry)

def setup_logging(log_level: str = "INFO", log_file: str = None, structured: bool = False) -> logging.Logger:
    """
    Configures and returns a logging.Logger instance with the specified log level.
    Adds handlers for console output and optionally file output with rotation.
    Supports structured JSON logs and dynamic log level changes.
    """
    logger = logging.getLogger("omiverse")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # Avoid adding multiple handlers if called multiple times
    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler()
        if structured:
            formatter = JSONFormatter()
        else:
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler with rotation if log_file is specified
        if log_file:
            file_handler = RotatingFileHandler(log_file, maxBytes=10*1024*1024, backupCount=5)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger

def set_log_level(log_level: str):
    """
    Dynamically sets the log level for the omiverse logger.
    Useful for CLI options that change logging verbosity at runtime.
    """
    logger = logging.getLogger("omiverse")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

def reconfigure_logging(log_level: str = "INFO", log_file: str = None, structured: bool = False):
    """
    Reconfigures the logging setup with new parameters.
    Removes existing handlers and sets up new ones.
    """
    logger = logging.getLogger("omiverse")
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    # Re-setup with new parameters
    setup_logging(log_level, log_file, structured)

# Global logger instance
logger = setup_logging()
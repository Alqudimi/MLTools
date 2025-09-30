"""Logging utilities"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logging(
    name: str = 'mltools',
    level: str = 'INFO',
    log_dir: Optional[str] = None,
    console: bool = True,
    file: bool = True
) -> logging.Logger:
    """
    Setup comprehensive logging system
    
    Parameters:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        console: Enable console logging
        file: Enable file logging
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if file:
        if log_dir is None:
            log_dir = Path('logs')
        else:
            log_dir = Path(log_dir)
        
        log_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'{name}_{timestamp}.log'
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = 'mltools', level: str = 'INFO') -> logging.Logger:
    """
    Get or create a logger instance
    
    Parameters:
        name: Logger name
        level: Logging level
    
    Returns:
        Logger instance
    """
    return setup_logging(name=name, level=level)

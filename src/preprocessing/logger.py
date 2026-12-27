"""src/preprocessing/logger.py — shared logger for the whole project."""
import logging, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import LOGS_DIR


def get_logger(name: str = "iocl") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(LOGS_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger

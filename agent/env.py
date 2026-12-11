"""Load the project's .env once, before any module reads an environment variable.

The path is fixed (repo root, next to models.toml), so it does not depend on the directory the
program is started from. A variable that is already set in the shell wins over the .env file.
Import this module first in every module that reads os.getenv at import time.
"""
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_FILE, override=False)

"""Creates the Databento client from the key in .env."""

import os
import sys

from dotenv import load_dotenv


def create_client(project_root):
    """The key is never printed."""
    import databento

    load_dotenv(project_root / ".env")
    api_key = os.environ.get("DATABENTO_API_KEY", "")
    if api_key == "":
        print("Missing key: create a .env file at the repo root with the line DATABENTO_API_KEY=your_key")
        sys.exit(1)
    return databento.Historical(api_key)

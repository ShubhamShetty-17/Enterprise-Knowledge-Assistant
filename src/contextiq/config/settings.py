import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Google API configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Model configuration
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")


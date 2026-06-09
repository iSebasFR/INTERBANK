import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', '')
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
    # Usa UNO de estos modelos (con el prefijo 'models/')
    MODEL_NAME = 'models/gemini-2.5-flash-lite'  # ← Recomendado
    # MODEL_NAME = 'models/gemini-flash-latest'  # Alternativa
    MAX_RESPONSE_TOKENS = 500
    TEMPERATURE = 0.7
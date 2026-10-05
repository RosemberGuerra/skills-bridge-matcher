import os
import certifi

# Windows / Anaconda SSL fix
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from helpers import (
    load_taxonomy,
    extract_pdfs_from_zip,
    generate_content_with_retry,
    build_consolidated_pdf
)
from helper2 import generate_with_retry

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

for m in client.models.list():
    print(m.name)
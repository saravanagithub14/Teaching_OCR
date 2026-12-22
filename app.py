"""
Food Label Reader
-----------------
Takes a photo of a food label, reads the text with OCR (Tesseract),
then asks an AI model (via Groq) to explain the ingredients in plain English.

Steps:
  1. Read the text from the photo        (pytesseract)
  2. Keep only the ingredients part      (plain Python string tricks)
  3. Ask the AI to write a food report   (Groq API)
  4. Show the report in the terminal
"""

# --- Setup (run once in the terminal before using this script) --------------
#   pip install pytesseract pillow groq python-dotenv
#
# Tesseract itself is a separate program, not a pip package:
#   Windows: https://github.com/UB-Mannheim/tesseract/wiki
#   Mac:     brew install tesseract
#   Linux:   sudo apt install tesseract-ocr

import os  # Lets us read environment variables (where our API key ends up)

import pytesseract  # Python wrapper around the Tesseract OCR program
from dotenv import load_dotenv  # Loads key=value pairs from the .env file
from groq import Groq  # Official client for talking to Groq's AI models
from PIL import Image  # Pillow: opens image files so Tesseract can read them

# Windows only: remove the # below if Python can't find Tesseract.
# This tells pytesseract exactly where tesseract.exe is installed.
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- Load the secret API key ------------------------------------------------
# load_dotenv() finds the .env file and copies its values into os.environ,
# so the key never has to be written inside this script (safer to share).
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")  # Returns None if the key is missing

# Stop early with a friendly message if the key is missing or still the
# placeholder text, instead of crashing later with a confusing API error.
if not API_KEY or API_KEY == "paste-your-groq-key-here":
    raise SystemExit("No API key found. Open the .env file and paste your Groq key.")

# --- 1. Read the text from the photo ----------------------------------------
photo = input("Photo file name: ")  # e.g. label.jpg (must be in this folder)

# Image.open() loads the picture; image_to_string() runs OCR on it and
# returns everything Tesseract could read as one long string.
text = pytesseract.image_to_string(Image.open(photo))

# --- 2. Keep only the text from the word "ingredients" onwards --------------
# Labels also contain brand names, slogans, barcodes etc. that confuse the AI.
# .lower() makes the search case-insensitive ("INGREDIENTS", "Ingredients"...).
# .find() returns the position of the word, or -1 if it isn't there.
start = text.lower().find("ingredients")
if start != -1:            # Only trim if the word was actually found;
    text = text[start:]    # otherwise keep the full text as a fallback.

# Show the OCR result so the user can check Tesseract read it correctly.
print("\n--- Text found ---\n" + text)

# --- 3. Ask the AI to explain the ingredients -------------------------------
# The prompt is the instruction we send to the AI. Being specific here
# (headings, plain text, "do not make any up") gives more reliable output.
# The f-string inserts the OCR text at the end, where {text} is.
prompt = f"""Write a short food report in simple English.
Use these headings: Summary, Ingredients explained, Allergens, Health concerns.
Use plain text only, no tables or markdown symbols.
Only use ingredients from this label text. Do not make any up.

{text}"""

client = Groq(api_key=API_KEY)  # Create a connection to Groq using our key

# Send the prompt to the model. "messages" is a chat history: here it is a
# single message from the "user" (us) containing the prompt.
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",  # Which AI model on Groq should answer
    messages=[{"role": "user", "content": prompt}],
)

# The API can return several answers ("choices"); we take the first one
# and pull out just the text of the reply.
report = response.choices[0].message.content

# --- 4. Show the report in the terminal -------------------------------------
print("--- Food report ---\n" + report)

# Always remind the user that AI output is not guaranteed to be correct.
print("\nAI can be wrong. If you have an allergy, trust the pack.")

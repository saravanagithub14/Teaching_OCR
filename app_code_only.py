import os

import pytesseract
from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY or API_KEY == "paste-your-groq-key-here":
    raise SystemExit("No API key found. Open the .env file and paste your Groq key.")

photo = input("Photo file name: ")
text = pytesseract.image_to_string(Image.open(photo))

start = text.lower().find("ingredients")
if start != -1:
    text = text[start:]
print("\n--- Text found ---\n" + text)

prompt = f"""Write a short food report in simple English.
Use these headings: Summary, Ingredients explained, Allergens, Health concerns.
Use plain text only, no tables or markdown symbols.
Only use ingredients from this label text. Do not make any up.

{text}"""

client = Groq(api_key=API_KEY)
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
)
report = response.choices[0].message.content

print("--- Food report ---\n" + report)
print("\nAI can be wrong. If you have an allergy, trust the pack.")

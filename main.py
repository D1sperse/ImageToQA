import base64
import io
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
from dotenv import load_dotenv

import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageRequest(BaseModel):
    image_base64: str
    question: str


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/answer-image")
def answer_image(req: ImageRequest):

    img_bytes = base64.b64decode(req.image_base64)

    image = Image.open(io.BytesIO(img_bytes))

    prompt = f"""
You are an OCR + chart + table + document QA assistant.

Answer ONLY the value requested.

Rules:

- If numeric, return only the number.
- No currency symbols.
- No commas unless present in answer.
- No units.
- No explanation.
- Return a plain string.
- If text is requested, return only that text.
- Never answer in a sentence.

Question:
{req.question}
"""

    response = model.generate_content([prompt, image])

    return {
        "answer": response.text.strip()
    }
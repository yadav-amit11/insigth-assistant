import os
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv()

def ask_llm(prompt):
    try:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        reply = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL"), contents=prompt)
        return reply.text
    except Exception as err:
        print("Gemini failed, trying Groq:", err)
        reply = Groq(api_key=os.getenv("GROQ_API_KEY")).chat.completions.create(
            model=os.getenv("GROQ_MODEL"),
            messages=[{"role": "user", "content": prompt}])
        return reply.choices[0].message.content
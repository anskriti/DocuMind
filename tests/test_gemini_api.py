
import os

from dotenv import load_dotenv
from google import genai


# STEP 1: Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )


# STEP 2: Create Gemini client
client = genai.Client(api_key=api_key)


# STEP 3: Prepare prompt
prompt = """
You are an AI assistant.

Explain Retrieval-Augmented Generation (RAG)
in simple language.

Give one practical example.
"""


# STEP 4: Send request to Gemini
print("\nSending request to Gemini...\n")

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)


# STEP 5: Display response
print("=" * 60)
print("GEMINI RESPONSE")
print("=" * 60)

print(response.text)

print("\n" + "=" * 60)
print("API REQUEST COMPLETED")
print("=" * 60)

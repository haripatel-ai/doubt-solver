from google import genai
from google.genai import types

client = genai.Client()  # reads GEMINI_API_KEY from the environment

SYSTEM = """You are a patient tutor helping students solve doubts.
Explain step by step in simple language with a small example,
and check at the end whether the explanation made sense."""

chat = client.chats.create(
   model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(system_instruction=SYSTEM),
)

while True:
    user = input("You: ")
    reply = chat.send_message(user)
    print("Bot:", reply.text)
    
import anthropic

client = anthropic.Anthropic()
history = []

SYSTEM = """You are a patient tutor helping students solve doubts.
Explain step by step in simple language with a small example,
and check at the end whether the explanation made sense."""

while True:
    user = input("You: ")
    history.append({"role": "user", "content": user})
    reply = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1000,
        system=SYSTEM,
        messages=history,
    )
    text = reply.content[0].text
    history.append({"role": "assistant", "content": text})
    print("Bot:", text)
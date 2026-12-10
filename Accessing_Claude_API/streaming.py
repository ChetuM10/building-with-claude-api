import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-sonnet-5-5"


def add_user_message(message, text):
    message.append({"role": "user", "content": text})


messages = []


def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})


while True:
    user_input = input("> ")
    if user_input.lower() == "exit":
        break

    add_user_message(messages, user_input)

    full_reply = ""
    with client.messages.stream(
        model=model,
        max_tokens=1000,
        messages=messages
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_reply += text

    print("\n")
    add_assistant_message(messages, full_reply)

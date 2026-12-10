import os
from anthropic import Anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-sonnet-4-5"


def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})


def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})


def chat(messages, stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
    }
    if stop_sequences:
        params["stop_sequences"] = stop_sequences

    response = client.messages.create(**params)
    return response.content[0].text


messages = []

add_user_message(
    messages, "Generate three diferent sample AWS CLI commands0 Each should be very short.")

add_assistant_message(messages, "```json")
text = chat(messages, stop_sequences=["```"])

print(text)

# clean_json = json.loads(text.strip())
# print("\nParsed JSON:", clean_json)

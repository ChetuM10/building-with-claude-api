import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-sonnet-5-5"


def add_user_message(message, text):
    message.append({"role": "user", "content": text})


# def add_assistant_message(message, text):
#     message.append({"role": "assistant", "content": text})


def chat(messages, system=None, temperature=1.0):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature
    }

    if system:
        params["system"] = system

    response = client.messages.create(**params)
    for block in response.content:
        if block.type == "text":
            return block.text
    # return response.content[0].text


messages = []

while True:
    user_input = input("> ")

    if user_input.lower() == "exit":
        break

    add_user_message(messages, user_input)

    answer = chat(messages, temperature=1.0)

    # add_assistant_message(messages, answer)

    print("\n----\nClaude's response:\n")
    print(answer)
    print("\n----\n")

system_prompt = "You are a researcher who digs deep and answers with simple example to make the user understand their queries."
# add_user_message(messages, "Give me an idea for a movie.")
# answer = chat(messages, temperature=0)
# print(answer)

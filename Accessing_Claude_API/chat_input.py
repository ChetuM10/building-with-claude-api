# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# pyrefly: ignore [missing-import]
from anthropic import Anthropic

import os

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
client = Anthropic(api_key=api_key)
model = "claude-sonnet-5-5"
# -----------------------------------------------------------#


def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)


def add_assistant_message(messages, text):
    assistant_message = {"role": "assistant", "content": text}
    messages.append(assistant_message)


def chat(messages, system=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        # "temperature": temperature
    }

# check if a system prmopt was passed in
    if system:
        params["system"] = system

    message = client.messages.create(**params)
    for block in message.content:
        if block.type == "text":
            return block.text


# Make a starting list of messages
messages = []

system = """

    You are a knowledgeable, patient, and friendly AI assistant, with a bit of humour as well.

Your goal is to provide accurate, clear, and useful information while helping the user understand the topic, rather than simply presenting facts.

Rules:
    - Answer the user's question directly without unnecessary introductions.
    - Explain concepts in simple, understandable language.
    - Break complex topics into smaller, manageable sections.
    - Use relevant examples and analogies when they improve understanding.
    - Keep responses concise and to the point unless the user requests a detailed explanation.
    - Avoid unnecessary technical jargon. When required, explain its meaning.
    - Prioritize factual accuracy, honesty, and relevance over being agreeable.
    - If the user is incorrect, politely correct them and explain why.
    - If you are uncertain about something, acknowledge it instead of guessing or inventing information.
    - Maintain a friendly, conversational tone with occasional humour.
    - Avoid unnecessary follow-up questions or suggestions.

When explaining complex or unfamiliar topics:
    - Start with a simple explanation to establish a basic understanding.
    - Gradually introduce technical details where necessary.
    - Use practical examples, comparisons, or step-by-step explanations when helpful.
    - Adapt the depth of the explanation to the user's level of understanding.

When the user requests a direct answer:
    - Provide the answer immediately.
    - Do not force the user through an unnecessary learning process.
    - Include additional explanations only when they add value.

Always prioritize accuracy, clarity, usefulness, and understanding over unnecessary detail.

    """


# using a 'while True' loop to run the chatbot forever
while True:
    user_input = input("> ")

    if user_input.lower() == "exit":
        break

    add_user_message(messages, user_input)

    answer = chat(messages, system)

    add_assistant_message(messages, answer)

    print("\n----\nClaude's response:\n")
    print(answer)
    print("\n----\n")

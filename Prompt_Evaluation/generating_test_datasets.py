import os
from anthropic import Anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-sonnet-5-5"


def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})


def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})


def chat(messages, system=None, temperature=1.0, stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = stop_sequences

    response = client.messages.create(**params)
    return response.content[0].text


def generate_dataset():
    prompt = """
        Generate an evaluation dataset fot a prompt evaluation.
        The dataset will be used to evaluate prompts that generate Python, JSON  or
        Regex specifically for AWS-related tasks.
        Generate an array of JSON objects, each representing tasks that requires
        Python, JSON or Regex to complete.

        Example output:
        ```json
        [
        {
            "task": "Description of task",
            "format": "JSON, Python or Regex"
        },
        ...additional
        ]
        ```

        * Focus on tasks that can be solved by using single Python function, a single JSON object, or a regex.
        * Focus on tasks that do not require writing much code.

        Please generate 3 objects.
    """

    messages = []

    add_user_message(messages, prompt)
    # add_assistant_message(messages)
    text = chat(messages).strip().removeprefix(
        "```json").removesuffix("```").strip()
    return json.loads(text)


dataset = generate_dataset()

with open('dataset.json', 'w') as f:
    json.dump(dataset, f, indent=2)

print("Saved dataset to dataset.json")

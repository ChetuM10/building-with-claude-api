# Load env variables and create client
from datetime import datetime, timedelta
import json
import os
from pprint import pprint
from anthropic import Anthropic
from anthropic.types import Message
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-haiku-5-5"


# Helper functions (now support both plain strings and multi-block Message objects)
def add_user_message(messages, message):
    user_message = {
        "role": "user",
        "content": message.content if isinstance(message, Message) else message,
    }
    messages.append(user_message)


def add_assistant_message(messages, message):
    assistant_message = {
        "role": "assistant",
        "content": message.content if isinstance(message, Message) else message,
    }
    messages.append(assistant_message)


def chat(messages, system=None, stop_sequences=None, tools=None):
    params = {
        "model": model,
        "max_tokens": 4000,
        "messages": messages,
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = stop_sequences
    if tools:
        params["tools"] = tools

    # Return the full Message object so we keep TextBlock + ToolUseBlock
    return client.messages.create(**params)


def text_from_message(message):
    """Extracts and joins all text blocks from a Message object or message dict."""
    content = message["content"] if isinstance(
        message, dict) else message.content
    return "\n".join(
        block.text for block in content if block.type == "text"
    )


# 1 - Tool functions
def get_current_datetime(date_format="%Y-%m-%d %H:%M:%S"):
    if not date_format:
        raise ValueError("date_format cannot be empty")
    return datetime.now().strftime(date_format)


def add_duration_to_datetime(
    datetime_str, duration=0, unit="days", input_format="%Y-%m-%d"
):
    date = datetime.strptime(datetime_str, input_format)

    if unit == "seconds":
        new_date = date + timedelta(seconds=duration)
    elif unit == "minutes":
        new_date = date + timedelta(minutes=duration)
    elif unit == "hours":
        new_date = date + timedelta(hours=duration)
    elif unit == "days":
        new_date = date + timedelta(days=duration)
    elif unit == "weeks":
        new_date = date + timedelta(weeks=duration)
    else:
        raise ValueError(f"Unsupported time unit: {unit}")

    return new_date.strftime("%A, %B %d, %Y %I:%M:%S %p")


# 2 - Tool JSON schemas (tell Claude what tools exist and what inputs they take)
get_current_datetime_schema = {
    "name": "get_current_datetime",
    "description": "Returns the current date and time formatted according to the specified format.",
    "input_schema": {
        "type": "object",
        "properties": {
            "date_format": {
                "type": "string",
                "description": "A Python strftime format string (e.g., '%Y-%m-%d %H:%M:%S' or '%H:%M:%S').",
                "default": "%Y-%m-%d %H:%M:%S",
            }
        },
        "required": [],
    },
}

add_duration_to_datetime_schema = {
    "name": "add_duration_to_datetime",
    "description": "Adds a specified duration of time to a given date/time string.",
    "input_schema": {
        "type": "object",
        "properties": {
            "datetime_str": {
                "type": "string",
                "description": "The starting date/time string.",
            },
            "duration": {
                "type": "number",
                "description": "The amount of time to add (can be negative to subtract).",
                "default": 0,
            },
            "unit": {
                "type": "string",
                "description": "The unit of time to add.",
                "enum": ["seconds", "minutes", "hours", "days", "weeks"],
                "default": "days",
            },
            "input_format": {
                "type": "string",
                "description": "The strptime format of datetime_str.",
                "default": "%Y-%m-%d",
            },
        },
        "required": ["datetime_str"],
    },
}

tools = [get_current_datetime_schema, add_duration_to_datetime_schema]


# Tool execution helpers
def run_tool(tool_name, tool_input):
    if tool_name == "get_current_datetime":
        return get_current_datetime(**tool_input)
    elif tool_name == "add_duration_to_datetime":
        return add_duration_to_datetime(**tool_input)
    raise ValueError(f"Unknown tool: {tool_name}")


def run_tools(message):
    """Runs every tool_use block in Claude's response and returns tool_result blocks."""
    tool_requests = [
        block for block in message.content if block.type == "tool_use"]
    tool_result_blocks = []

    for tool_request in tool_requests:
        try:
            tool_output = run_tool(tool_request.name, tool_request.input)
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_request.id,
                    "content": json.dumps(tool_output),
                    "is_error": False,
                }
            )
        except Exception as e:
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_request.id,
                    "content": f"Error: {e}",
                    "is_error": True,
                }
            )

    return tool_result_blocks


def run_conversation(messages):
    """Loops until Claude finishes without requesting any more tools."""
    while True:
        response = chat(messages, tools=tools)
        add_assistant_message(messages, response)

        if response.stop_reason != "tool_use":
            break

        tool_results = run_tools(response)
        add_user_message(messages, tool_results)

    return messages


if __name__ == "__main__":
    messages = []
    add_user_message(
        messages, "What is the exact time, formatted as HH:MM:SS?")
    run_conversation(messages)
    pprint(messages)
    print("\nFinal answer:", text_from_message(messages[-1]))

import ast
import json
import os
import re
from anthropic import Anthropic
from dotenv import load_dotenv
from statistics import mean

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-haiku-5-5"


def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})


def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})


def chat(messages, system=None, stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
    }
    if system:
        params["system"] = system
    if stop_sequences:
        params["stop_sequences"] = stop_sequences

    response = client.messages.create(**params)
    for block in response.content:
        if block.type == "text":
            return block.text


def run_prompt(test_case):
    """Merges the prompt and test case input, then returns the result."""
    prompt = f"""
Please solve the following task:

{test_case["task"]}

Guidelines: 
- handle edge cases and invalid inputs appropriately.
- Respond only with raw code, JSON or regex pattern.
- Do not include any formatting, explanations or extra text.
"""
    messages = []
    add_user_message(messages, prompt)
    output = chat(messages)
    return output


def grade_by_model(test_case, output):
    # Create evaluation prompt
    eval_prompt = f"""
    You are an expert code reviewer. Evaluate this AI-generated solution.
    
    Task: {test_case["task"]}
    Solution: {output}
    
    Provide your evaluation as a raw JSON object with:
    - "strengths": An array of 1-3 key strengths
    - "weaknesses": An array of 1-3 key areas for improvement  
    - "reasoning": A concise explanation of your assessment
    - "score": A number between 1-10

    Respond with JSON. Keep your response concise and direct.
    Example response shape:
    {{
        "strengths": string[],
        "weaknesses": string[],
        "reasoning": string[],
        "score": number
    }}
    """

    messages = []
    add_user_message(messages, eval_prompt)
    # add_assistant_message(messages, "```json")

    eval_text = chat(messages).strip().removeprefix(
        "```json").removesuffix("```").strip()
    return json.loads(eval_text)


# Checks if the output is valid JSON (10 if valid, 0 if broken)
def validate_json(text):
    try:
        json.loads(text.strip())
        return 10
    except json.JSONDecodeError:
        return 0


# Checks if the output is valid Python syntax (10 if valid, 0 if syntax error)
def validate_python(text):
    try:
        ast.parse(text.strip())
        return 10
    except SyntaxError:
        return 0


# Checks if the output is a valid regex pattern (10 if valid, 0 if invalid)
def validate_regex(text):
    try:
        re.compile(text.strip())
        return 10
    except re.error:
        return 0


# Picks the right syntax checker based on the test case's "format" field
def grade_syntax(output, test_case):
    # Lowercase so "JSON", "Python", "Regex" in dataset.json all match cleanly
    fmt = test_case["format"].lower()
    if fmt == "json":
        return validate_json(output)
    if fmt == "python":
        return validate_python(output)
    return validate_regex(output)


def run_test_case(test_case):
    """Calls run_prompt, then grades the result."""
    output = run_prompt(test_case)

    # 1. Ask Claude to grade the quality of the answer (1-10)
    model_grade = grade_by_model(test_case, output)
    model_score = model_grade["score"]

    # 2. Check the syntax with Python code (10 or 0)
    syntax_score = grade_syntax(output, test_case)

    # 3. Combine both scores equally into the final score
    score = (model_score + syntax_score) / 2
    reasoning = model_grade["reasoning"]

    return {
        "output": output,
        "test_case": test_case,
        "score": score,
        "reasoning": reasoning
    }


def run_eval(dataset):
    """Loads the dataset and calls run_test_case with each case."""
    results = []

    for test_case in dataset:
        result = run_test_case(test_case)
        results.append(result)

    average_score = mean([result["score"] for result in results])
    print(f"Average Score: {average_score}")

    return results


if __name__ == "__main__":
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    results = run_eval(dataset)
    print(json.dumps(results, indent=2))

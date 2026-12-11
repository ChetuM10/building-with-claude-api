# Imports
from concurrent.futures import ThreadPoolExecutor, as_completed
import html
import json
import os
from statistics import mean
from anthropic import Anthropic
from dotenv import load_dotenv


# Client initialization and helper functions
load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-sonnet-5-5"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_path(file_path):
    """Resolves relative paths inside the Prompt_Engineering folder."""
    if os.path.isabs(file_path):
        return file_path
    return os.path.join(BASE_DIR, file_path)


def add_user_message(messages, text):
    messages.append({"role": "user", "content": text})


def add_assistant_message(messages, text):
    messages.append({"role": "assistant", "content": text})


def chat(messages, system=None, stop_sequences=None):
    params = {
        "model": model,
        "max_tokens": 6000,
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
    return ""


def parse_json_response(text):
    """Strips markdown code fences if present and parses JSON."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    return json.loads(cleaned.strip())


# Report Builder
def build_evaluation_report(results, output_file="output.html"):
    """Generates a readable HTML report from evaluation results."""
    avg_score = round(mean([r["score"] for r in results]), 2) if results else 0

    rows_html = []
    for idx, item in enumerate(results, start=1):
        inputs_pretty = html.escape(
            json.dumps(item["prompt_inputs"], indent=2))
        output_pretty = html.escape(item["output"])
        reasoning_pretty = html.escape(str(item.get("reasoning", "")))
        strengths = "".join(
            f"<li>{html.escape(str(s))}</li>" for s in item.get("strengths", [])
        )
        weaknesses = "".join(
            f"<li>{html.escape(str(w))}</li>" for w in item.get("weaknesses", [])
        )

        rows_html.append(f"""
        <div class="card">
            <div class="card-header">
                <span>Test Case #{idx}</span>
                <span class="score">Score: {item["score"]} / 10</span>
            </div>
            <h3>Inputs</h3>
            <pre>{inputs_pretty}</pre>
            <h3>Model Output</h3>
            <pre>{output_pretty}</pre>
            <h3>Reasoning</h3>
            <p>{reasoning_pretty}</p>
            <div class="grid">
                <div><h4>Strengths</h4><ul>{strengths}</ul></div>
                <div><h4>Weaknesses</h4><ul>{weaknesses}</ul></div>
            </div>
        </div>
        """)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <title>Prompt Evaluation Report</title>
    <style>
        body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; background: #f7f7f8; color: #1f2328; }}
        .summary {{ background: #fff; padding: 1.25rem; border-radius: 8px; border: 1px solid #d0d7de; margin-bottom: 1.5rem; }}
        .card {{ background: #fff; padding: 1.25rem; border-radius: 8px; border: 1px solid #d0d7de; margin-bottom: 1rem; }}
        .card-header {{ display: flex; justify-content: space-between; font-weight: 700; font-size: 1.1rem; margin-bottom: 0.75rem; }}
        .score {{ color: #0969da; }}
        pre {{ background: #f6f8fa; padding: 0.75rem; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }}
    </style>
</head>
<body>
    <div class="summary">
        <h1>Prompt Evaluation Report</h1>
        <p><strong>Total Cases:</strong> {len(results)} | <strong>Average Score:</strong> {avg_score} / 10</p>
    </div>
    {"".join(rows_html)}
</body>
</html>"""

    report_path = resolve_path(output_file)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return report_path


# PromptEvaluator Implementation
class PromptEvaluator:
    def __init__(self, max_concurrent_tasks=1):
        # Controls how many API calls run in parallel (keep low to avoid rate limits)
        self.max_concurrent_tasks = max_concurrent_tasks

    def generate_dataset(
        self,
        task_description,
        prompt_inputs_spec,
        output_file="dataset.json",
        num_cases=3,
    ):
        """Uses Claude to generate a JSON dataset of test cases and saves it."""
        spec_json = json.dumps(prompt_inputs_spec, indent=2)
        prompt = f"""
Generate a diverse evaluation dataset for testing a prompt.

Task description:
{task_description}

Each item in the dataset must be a JSON object with these exact keys and meanings:
{spec_json}

Requirements:
- Generate exactly {num_cases} distinct, realistic test cases.
- Vary the values across edge cases and common scenarios.
- Respond ONLY with a raw JSON array of objects (no markdown, no ```json fences, no extra text).
"""
        messages = []
        add_user_message(messages, prompt)
        raw_response = chat(messages)
        dataset = parse_json_response(raw_response)

        dataset_path = resolve_path(output_file)
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2)

        print(f"Saved {len(dataset)} test cases to {dataset_path}")
        return dataset

    def _grade_output(self, prompt_inputs, output, extra_criteria=""):
        """Uses Claude as a judge to score a single prompt output from 1 to 10."""
        criteria_section = (
            f"\nAdditional evaluation criteria:\n{extra_criteria}\n"
            if extra_criteria.strip()
            else ""
        )
        eval_prompt = f"""
You are an expert evaluator. Grade the following AI-generated output for the given inputs.

Inputs:
{json.dumps(prompt_inputs, indent=2)}

Output:
{output}
{criteria_section}
Respond ONLY with a raw JSON object (no markdown, no ```json fences) with:
- "strengths": An array of 1-3 short strings
- "weaknesses": An array of 1-3 short strings
- "reasoning": A concise explanation of the score
- "score": An integer from 1 to 10
"""
        messages = []
        add_user_message(messages, eval_prompt)
        raw_eval = chat(messages)
        return parse_json_response(raw_eval)

    def _evaluate_single_case(self, run_prompt_function, prompt_inputs, extra_criteria=""):
        """Runs the user's prompt function on one test case and grades the result."""
        output = run_prompt_function(prompt_inputs)
        grade = self._grade_output(prompt_inputs, output, extra_criteria)
        return {
            "prompt_inputs": prompt_inputs,
            "output": output,
            "score": grade["score"],
            "strengths": grade.get("strengths", []),
            "weaknesses": grade.get("weaknesses", []),
            "reasoning": grade.get("reasoning", ""),
        }

    def run_evaluation(
        self,
        run_prompt_function,
        dataset_file="dataset.json",
        extra_criteria="",
        output_json="output.json",
        output_html="output.html",
    ):
        """Runs evaluation across the dataset, saves JSON + HTML reports, and returns results."""
        dataset_path = resolve_path(dataset_file)
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        results = [None] * len(dataset)
        with ThreadPoolExecutor(max_workers=self.max_concurrent_tasks) as executor:
            future_to_idx = {
                executor.submit(
                    self._evaluate_single_case,
                    run_prompt_function,
                    test_case,
                    extra_criteria,
                ): idx
                for idx, test_case in enumerate(dataset)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()

        avg_score = mean([r["score"] for r in results]) if results else 0
        print(f"Average Score: {avg_score:.2f} / 10")

        json_path = resolve_path(output_json)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        report_path = build_evaluation_report(results, output_file=output_html)
        print(f"Saved results to {json_path} and report to {report_path}")
        return results


if __name__ == "__main__":
    # Create an instance of PromptEvaluator
    # Increase `max_concurrent_tasks` for greater concurrency, but beware of rate limit errors!
    evaluator = PromptEvaluator(max_concurrent_tasks=1)

    dataset = evaluator.generate_dataset(
        # Describe the purpose or goal of the prompt you're trying to test
        task_description="Write a compact, concise 1 day meal plan for a single athlete",
        # Describe the different inputs that your prompt requires
        prompt_inputs_spec={
            "height": "Athlete's height in cm",
            "weight": "Athlete's weight in kg",
            "goal": "Goal of the athlete",
            "restrictions": "Dietary restrictions of the athlete",
        },
        # Where to write the generated dataset
        output_file="dataset.json",
        # Number of test cases to generate (recommend keeping this low if you're getting rate limit errors; video uses 50)
        num_cases=3,
    )

    # Define and run the prompt you want to evaluate, returning the raw model output
    # This function is executed once for each test case
    def run_prompt(prompt_inputs):
        prompt = f"""
Generate a one-day meal plan for an athelete that meets the dietary restrictions.

<athelete>
- Height: {prompt_inputs["height"]}
- Weight: {prompt_inputs["weight"]}
- Goal: {prompt_inputs["goal"]}
- Dietary restrictions: {prompt_inputs["restrictions"]}
</athelete>

Guidelines: 
1. Calculate daily calories needed
2. Figure out protein, fat, carb amounts
3. Plan meal timing around workouts
4. Choose foods that fit restrictions
5. Set portion sizes in grams
6. Adjust for budget if needed
"""
        messages = []
        add_user_message(messages, prompt)
        return chat(messages)

    results = evaluator.run_evaluation(
        run_prompt_function=run_prompt,
        dataset_file="dataset.json",
        extra_criteria="""
The output should include:
- Daily caloric total
- Macronutrient breakdown
- Meals with exact foods, portions, and timing
""",
    )

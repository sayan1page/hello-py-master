import asyncio
import json
from collections.abc import Callable
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, TypedDict
import math

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam

# These imports are USED ONLY for generating the expected answer in main().
# The agent does not have access to them.
from sklearn.metrics import accuracy_score, f1_score

MAX_TOKENS = 2048  # Increased slightly for more complex code


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        # Allow common data science imports
        namespace = {"__builtins__": __import__("builtins")}
        try:
            import numpy as np
            namespace["np"] = np
        except ImportError:
            pass
        
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-3-haiku-20240307", # Using a specific Haiku version
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=MAX_TOKENS, tools=tools, messages=messages
        )

        assert response.stop_reason in ["max_tokens", "tool_use", "end_turn"], (
            f"unsupported stop_reason {response.stop_reason}"
        )
        if response.stop_reason == "max_tokens":
            print(
                f"Model reached max_tokens limit {MAX_TOKENS}. Increase "
                "MAX_TOKENS, simplify your task, or update the code to provide "
                "a message back to the model when it exceeds MAX_TOKENS."
            )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        assert (
                            isinstance(tool_input, dict) and "expression" in tool_input
                        )
                        if verbose:
                            print("\nInput:")
                            print("```")
                            for line in tool_input["expression"].split("\n"):
                                print(f"{line}")
                            print("```")
                        result = handler(tool_input["expression"])
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == "submit_answer":
                        assert isinstance(tool_input, dict) and "answer" in tool_input
                        result = handler(tool_input["answer"])
                        submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


def grade_metrics(result: Any, expected: dict[str, float]) -> bool:
    """
    Custom grader for the metrics task.
    Checks for a dict with 'accuracy' and 'f1_score' keys,
    and compares values using math.isclose.
    """
    if not isinstance(result, dict):
        print(f"Grader fail: Result is not a dict (got {type(result)})")
        return False
    
    if 'accuracy' not in result or 'f1_score' not in result:
        print(f"Grader fail: Missing 'accuracy' or 'f1_score' key. Got {result.keys()}")
        return False

    try:
        acc = float(result['accuracy'])
        f1 = float(result['f1_score'])
        
        acc_close = math.isclose(acc, expected['accuracy'], abs_tol=1e-4)
        f1_close = math.isclose(f1, expected['f1_score'], abs_tol=1e-4)
    except (TypeError, ValueError) as e:
        print(f"Grader fail: Values are not numbers (got {result}). Error: {e}")
        return False

    if not acc_close:
        print(f"Grader fail: Accuracy mismatch. Got {acc}, expected {expected['accuracy']}")
    if not f1_close:
        print(f"Grader fail: F1 score mismatch. Got {f1}, expected {expected['f1_score']}")

    return acc_close and f1_close


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    expected_answer: Any,
    grader: Callable[[Any, Any], bool],  # Use a custom grader function
    verbose: bool = False,
) -> tuple[int, bool, Any]:
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=10, # Give it a few steps to think and code
        verbose=verbose,
    )

    # Use the custom grader
    success = grader(result, expected_answer)

    if success:
        print(f"✓ Run {run_id}: SUCCESS - Got {result}")
    else:
        print(f"✗ Run {run_id}: FAILURE - Got {result}, expected ~{expected_answer}")

    return run_id, success, result


async def main(concurrent: bool = True):
    """
    ## RL Task: Multi-Class Metrics Implementation (Accuracy & Macro-F1)

    **Objective:**
    This task requires the agent to calculate 'accuracy' and 'macro-F1 score' for a
    given set of `ground_truth` and `prediction` lists for a multi-class
    classification problem.

    **Skill:**
    This tests a fundamental ML researcher/engineer skill: understanding and
    implementing core evaluation metrics. Macro-F1 is non-trivial as it
    requires per-class calculation of precision, recall, and F1, followed by
    an unweighted average, including handling edge cases (division by zero).

    **Requirements:**
    - The agent must use the `python_expression` tool.
    - The agent is *banned* from using `sklearn.metrics` or similar high-level
      libraries to short-circuit the task.
    - The agent must submit a dictionary `{'accuracy': ..., 'f1_score': ...}`.
    - The grader checks both values using `math.isclose` for float robustness.

    **Pass Rate & Failure Modes (Target: 10-40%):**
    This task is designed to be challenging for models like Haiku.
    Common failure modes include:
    1.  **Metric Misinterpretation:** Calculating *micro* or *weighted* F1 instead
        of *macro* F1.
    2.  **Incorrect F1 Logic:** Errors in calculating per-class TP, FP, FN,
        or in the precision/recall formulas.
    3.  **Edge Case Failure:** Failing to handle division by zero (e.g., a class
        has no true labels or no predicted labels). The prompt guides them, but
        implementation is tricky.
    4.  **Formatting Error:** Submitting in a format other than the required
        dictionary, or with the wrong keys.
    5.  **Simple Math/Code Error:** A simple bug in their Python/numpy code.

    Multiple success paths exist (pure Python loops, numpy vectorization).
    """
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Will be passed to exec(). Use print() to output. Returns stdout. `numpy` is available as `np`.",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # --- Task Specific Setup ---
    # Data for the task
    ground_truth = [0, 1, 2, 0, 1, 2, 0, 2, 1]
    predictions = [0, 1, 1, 0, 1, 2, 1, 2, 2]

    # Calculate the ground truth answer *for the grader*
    # The agent will not have access to this.
    expected_accuracy = accuracy_score(ground_truth, predictions)
    expected_f1 = f1_score(ground_truth, predictions, average='macro', zero_division=0.0)
    
    expected_answer = {
        "accuracy": expected_accuracy,
        "f1_score": expected_f1
    }

    # The prompt for the agent
    prompt = f"""
You are given two lists from a multi-class classification task:
ground_truth = {ground_truth}
predictions = {predictions}

Your task is to calculate two metrics:
1.  **Accuracy:** The proportion of correct predictions.
2.  **Macro-F1 Score:** The unweighted average of the F1 score for each class.

You must perform the calculation yourself (e.g., using pure Python or numpy as `np`). 
Do **not** import the `sklearn.metrics` library.

When calculating F1 for a class, if precision and recall are both 0, the F1 score for that class is 0.0.

Use the `python_expression` tool to perform your calculations.
Finally, submit your answer as a Python dictionary with two keys, 'accuracy' and 'f1_score', using the `submit_answer` tool.
Your final answer's values should be floating-point numbers.
"""
    # --- End Task Specific Setup ---


    # Run the test 10 times and track success rate
    num_runs = 10

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print(f"Task: Multi-Class Metrics (Accuracy & Macro-F1)")
    print(f"Expected Answer: {expected_answer}")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            expected_answer=expected_answer,
            grader=grade_metrics,  # Pass the custom grader
            verbose=False, # Set to True for detailed agent traces
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes
    successes = sum(1 for _, success, _ in results)

    # Calculate and display pass rate
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")

    if not 10.0 <= pass_rate <= 40.0:
        print(f"\nWARNING: Pass rate ({pass_rate:.1f}%) is outside the target 10-40% range.")
        print("You may need to adjust the prompt difficulty or the model used.")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential execution
    asyncio.run(main(concurrent=True))
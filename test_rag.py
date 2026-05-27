from query_data import query_rag
from langchain_community.llms.ollama import Ollama

EVAL_PROMPT = """
Expected Response: {expected_response}
Actual Response: {actual_response}
---
(Answer with 'true' or 'false') Does the actual response match the expected response? 
"""


def test_fmea_binding_machine():
    assert query_and_validate(
        question="What is the recommended action plan when the drive motor of the Bindemaschine fails? (Answer in one sentence)",
        expected_response="replace the motor-gearbox unit",
    )


def test_fmea_crane_failure():
    assert query_and_validate(
        question="What failure mode is caused by missing lubrication on the crane drive motor? (Answer with the failure mode name only)",
        expected_response="Motor fällt aus",
    )


def test_shift_report_binding():
    assert query_and_validate(
        question="Was the binding band issue on the pickling line (Beize Abbindemaschine) resolved during shifts? (Answer with 'yes' or 'no')",
        expected_response="yes",
    )


def test_shift_report_besaeumschere():
    assert query_and_validate(
        question="What component was replaced when the Besäumschere initiator broke? (Answer in one or two words)",
        expected_response="Initiator",
    )


def query_and_validate(question: str, expected_response: str):
    response_text = query_rag(question)
    prompt = EVAL_PROMPT.format(
        expected_response=expected_response, actual_response=response_text
    )

    model = Ollama(model="gemma4:e4b")
    evaluation_results_str = model.invoke(prompt)
    evaluation_results_str_cleaned = evaluation_results_str.strip().lower()

    print(prompt)

    if "true" in evaluation_results_str_cleaned:
        # Print response in Green if it is correct.
        print("\033[92m" + f"Response: {evaluation_results_str_cleaned}" + "\033[0m")
        return True
    elif "false" in evaluation_results_str_cleaned:
        # Print response in Red if it is incorrect.
        print("\033[91m" + f"Response: {evaluation_results_str_cleaned}" + "\033[0m")
        return False
    else:
        raise ValueError(
            f"Invalid evaluation result. Cannot determine if 'true' or 'false'."
        )

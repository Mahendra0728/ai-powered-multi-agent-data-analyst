import json


def parse_json_response(response, expected_type, response_name):
    """
    Convert a Gemini JSON response into a Python object.

    Removes Markdown code fences, parses JSON, and checks the
    top-level Python type expected by the calling rule generator.
    """
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"Gemini returned an empty {response_name} response.")

    cleaned_response = response.strip()

    # Remove an opening Markdown code fence, such as ```json or ```
    if cleaned_response.startswith("```"):
        first_line, separator, remainder = cleaned_response.partition("\n")
        if separator:
            cleaned_response = remainder
        else:
            cleaned_response = ""

    # Remove a closing Markdown code fence
    cleaned_response = cleaned_response.strip()
    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3].strip()

    try:
        parsed_response = json.loads(cleaned_response)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Gemini returned invalid JSON for {response_name}. "
            f"Parser detail: {exc}"
        ) from exc

    if not isinstance(parsed_response, expected_type):
        expected_name = expected_type.__name__
        actual_name = type(parsed_response).__name__
        raise ValueError(
            f"Invalid {response_name} structure: expected {expected_name}, "
            f"received {actual_name}."
        )

    return parsed_response

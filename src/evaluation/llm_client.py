
"""OpenRouter client for Voyager's LLM-assisted case summaries.

API credentials are read from environment variables.

The client returns a structured evidence selection.
Evidence validation and analyst review remain the
responsibility of case_summary.py.
"""

import json
import os

import requests


OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

DEFAULT_MODEL = (
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
)

DEFAULT_TIMEOUT = 90
DEFAULT_MAX_TOKENS = 2048


class LLMClientError(RuntimeError):
    """Safe exception for LLM configuration or generation failures."""


class OpenRouterClient:
    """Callable OpenRouter adapter for generate_case_summary."""

    def __init__(
        self,
        model=None,
        timeout=DEFAULT_TIMEOUT,
        max_tokens=DEFAULT_MAX_TOKENS,
    ):

        self.model = (
            model
            or os.getenv("OPENROUTER_MODEL")
            or DEFAULT_MODEL
        ).strip()

        self.timeout = timeout
        self.max_tokens = max_tokens

        self.last_model = None
        self.last_usage = None

        if not self.model:
            raise ValueError("Model name must not be empty.")

        if timeout <= 0 or max_tokens <= 0:
            raise ValueError(
                "Timeout and max_tokens must be positive."
            )

    def __call__(self, prompt):
        """Generate a JSON evidence-selection plan."""

        self.last_model = None
        self.last_usage = None

        if not isinstance(prompt, str) or not prompt.strip():
            raise LLMClientError("LLM prompt must not be empty.")

        key = os.getenv(
            "OPENROUTER_API_KEY", ""
        ).strip()

        if not key:
            raise LLMClientError(
                "OPENROUTER_API_KEY is not configured."
            )

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "Voyager SIM-Box Fraud Detection",
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an evidence-selection assistant "
                        "for a telecom fraud detection system. "
                        "Follow the supplied evidence rules. "
                        "Return exactly one valid JSON object. "
                        "Do not invent observations or confirm fraud."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }

        try:

            response = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout,
                allow_redirects=False,
            )

        except requests.Timeout:

            raise LLMClientError(
                "OpenRouter request timed out."
            ) from None

        except requests.RequestException:

            raise LLMClientError(
                "Could not connect to OpenRouter."
            ) from None

        if response.status_code != 200:

            raise LLMClientError(
                f"OpenRouter returned HTTP "
                f"{response.status_code}."
            )

        try:
            result = response.json()

        except ValueError:

            raise LLMClientError(
                "OpenRouter returned invalid JSON."
            ) from None

        if not isinstance(result, dict):
            raise LLMClientError(
                "Unexpected OpenRouter response format."
            )

        self.last_model = result.get("model")
        self.last_usage = result.get("usage")

        if result.get("error"):
            raise LLMClientError(
                "OpenRouter returned a generation error."
            )

        try:

            choice = result["choices"][0]

            if choice.get("finish_reason") in {
                "length",
                "content_filter",
                "error",
            }:
                raise LLMClientError(
                    "LLM generation did not complete successfully."
                )

            content = choice["message"]["content"]

        except (KeyError, IndexError, TypeError):

            raise LLMClientError(
                "OpenRouter response contains no valid message."
            ) from None

        if not isinstance(content, str) or not content.strip():

            raise LLMClientError(
                "The LLM returned an empty response."
            )

        return self.parse_plan(content)

    @staticmethod
    def parse_plan(content):
        """Parse JSON without accepting arbitrary free-text claims."""

        content = content.strip()

        # Some models wrap valid JSON in Markdown fences.

        lines = content.splitlines()

        if (
            len(lines) >= 3
            and lines[0].strip().lower() in {
                "```json",
                "```",
            }
            and lines[-1].strip() == "```"
        ):
            content = "\n".join(lines[1:-1])

        try:

            plan = json.loads(content)

        except ValueError:

            raise LLMClientError(
                "LLM response is not valid JSON."
            ) from None

        if not isinstance(plan, dict):

            raise LLMClientError(
                "LLM response must be a JSON object."
            )

        # The existing case-summary module validates
        # evidence IDs, directions and permitted fields.

        return plan

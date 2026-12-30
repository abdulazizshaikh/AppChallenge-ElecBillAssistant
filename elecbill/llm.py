"""The only module that talks to the Claude API."""

import base64
import os
from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from elecbill.errors import BillError

MODEL = os.environ.get("ELECBILL_MODEL", "claude-opus-5-6")
MAX_TOKENS = 16_000
ATTEMPTS = 2

Output = TypeVar("Output", bound=BaseModel)


def make_client(api_key: str | None) -> anthropic.Anthropic:
    if not api_key:
        raise BillError("The Claude API key is missing. Set ANTHROPIC_API_KEY and try again.")
    return anthropic.Anthropic(api_key=api_key, timeout=180.0)


def image_block(png: bytes) -> dict:
    data = base64.standard_b64encode(png).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def ask(client: anthropic.Anthropic, system: str, content: list[dict],
        output_type: type[Output], effort: str = "medium") -> Output:
    """Send one request and return a validated object. Raises BillError on failure."""
    for _ in range(ATTEMPTS):
        try:
            response = client.beta.messages.parse(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=output_type,
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except ValidationError:
            continue  # the reply was cut short or malformed, so ask again
        except anthropic.APIError as error:
            raise BillError(_explain(error)) from error
        if response.stop_reason == "refusal":
            raise BillError("The model declined to process this request.")
        if response.stop_reason == "end_turn" and response.parsed_output is not None:
            return response.parsed_output
    raise BillError("The model did not return a usable result. Please try again.")


def _explain(error: anthropic.APIError) -> str:
    if isinstance(error, anthropic.AuthenticationError):
        return "The Claude API key was rejected. Check ANTHROPIC_API_KEY."
    if isinstance(error, anthropic.PermissionDeniedError):
        return "The Claude API denied access. Check the key's permissions, and any network limits on it."
    if isinstance(error, anthropic.RateLimitError):
        return "The Claude API usage limit was reached. Wait a minute and try again."
    if isinstance(error, anthropic.BadRequestError):
        return "The Claude API refused the request. Check the account's credit balance and the model name."
    if isinstance(error, anthropic.APIConnectionError):
        return "The Claude API can't be reached. Check the internet connection."
    return "The Claude API returned an error. Please try again shortly."

"""The only module that talks to the Claude API."""

import base64
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from elecbill.errors import BillError, ServiceError

OPUS = "claude-opus-5-6"
SONNET = "claude-sonnet-5-6"
HAIKU = "claude-haiku-5-5"


@dataclass(frozen=True)
class Job:
    """Which model does a piece of work, and how much effort it puts in."""

    model: str
    effort: str


# To change what the app uses, edit these three lines.
READ = Job(OPUS, "high")
ANSWER = Job(SONNET, "medium")
REPLY = Job(SONNET, "low")

MAX_TOKENS = 16_000
ATTEMPTS = 2

Output = TypeVar("Output", bound=BaseModel)


def make_client(api_key: str | None) -> anthropic.Anthropic:
    if not api_key:
        raise BillError("The Claude API key is missing. Set ANTHROPIC_API_KEY and try again.")
    return anthropic.Anthropic(api_key=api_key, timeout=180.0)


def text_block(text: str, cache: bool = False) -> dict:
    """With cache=True, everything up to and including this block is reused for about 5 minutes."""
    block = {"type": "text", "text": text}
    return block | {"cache_control": {"type": "ephemeral"}} if cache else block


def image_block(png: bytes) -> dict:
    data = base64.standard_b64encode(png).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def ask(client: anthropic.Anthropic, job: Job, system: str, content: list[dict],
        output_type: type[Output], on_usage: Callable | None = None) -> Output:
    """Send one request and return a validated object. Raises BillError on failure.

    on_usage receives the token usage of each attempt, or None if the reply was malformed.
    """
    options = {}
    if job.model != HAIKU:  # Haiku has no backup model for declined requests
        options = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    for _ in range(ATTEMPTS):
        try:
            response = client.beta.messages.parse(
                model=job.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": content}],
                output_format=output_type,
                output_config={"effort": job.effort},
                **options,
            )
        except ValidationError:
            if on_usage:
                on_usage(None)
            continue  # the reply was cut short or malformed, so ask again
        except anthropic.APIError as error:
            raise ServiceError(_explain(error)) from error
        if on_usage:
            on_usage(response.usage)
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

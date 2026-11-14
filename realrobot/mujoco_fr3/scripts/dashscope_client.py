"""Shared DashScope OpenAI-compatible client helpers.

Credentials are read from an environment variable or the project-local
``api.key`` file and are never written to artifacts or logs.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import pathlib
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.8-flash"
DEFAULT_API_KEY_PATH = pathlib.Path(__file__).resolve().parents[1] / "api.key"


def model_name(cli_value: str | None = None) -> str:
    return (cli_value or os.environ.get("DASHSCOPE_MODEL") or DEFAULT_MODEL).strip()


def _load_api_key() -> str:
    environment_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if environment_key:
        return environment_key

    configured_path = os.environ.get("DASHSCOPE_API_KEY_FILE", "").strip()
    key_path = (
        pathlib.Path(configured_path).expanduser()
        if configured_path
        else DEFAULT_API_KEY_PATH
    )
    if key_path.is_file():
        key = key_path.read_text(encoding="utf-8").strip()
        if key.startswith("DASHSCOPE_API_KEY="):
            key = key.split("=", 1)[1].strip().strip("'\"")
        if key and "\n" not in key and "\r" not in key:
            return key
        raise RuntimeError(f"DashScope API key file is empty or malformed: {key_path}")

    raise RuntimeError(
        "DashScope API key was not found. Set DASHSCOPE_API_KEY or create "
        f"the single-line key file: {key_path}"
    )


def _connection_settings() -> tuple[str, str, float]:
    api_key = _load_api_key()
    base_url = os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
    timeout = float(os.environ.get("DASHSCOPE_TIMEOUT_SECONDS", "180"))
    return api_key, base_url, timeout


def image_data_url(path: pathlib.Path) -> str:
    resolved = path.expanduser().resolve()
    mime_type = mimetypes.guess_type(resolved.name)[0] or "image/png"
    encoded = base64.b64encode(resolved.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def chat_completion(
    *,
    messages: list[dict[str, Any]],
    model: str | None = None,
    max_tokens: int = 1024,
    json_object: bool = True,
    metadata_out: dict[str, Any] | None = None,
    timeout_seconds: float | None = None,
    retries: int = 2,
) -> str:
    request: dict[str, Any] = {
        "model": model_name(model),
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if json_object:
        request["response_format"] = {"type": "json_object"}

    api_key, base_url, timeout = _connection_settings()
    if timeout_seconds is not None:
        timeout = float(timeout_seconds)
    endpoint = f"{base_url}/chat/completions"
    try:
        payload = _post_json(endpoint, api_key, request, timeout, retries=retries)
    except _DashScopeHTTPError as exc:
        # Some OpenAI-compatible model revisions do not expose response_format.
        if exc.status_code != 400 or "response_format" not in request:
            raise
        request.pop("response_format", None)
        payload = _post_json(endpoint, api_key, request, timeout, retries=retries)

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            f"DashScope response has no completion content: {_safe_error_payload(payload)}"
        ) from exc
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("DashScope returned an empty completion.")
    if metadata_out is not None:
        metadata_out.clear()
        metadata_out.update(
            {
                "model": payload.get("model", model_name(model)),
                "usage": payload.get("usage", {}),
            }
        )
    return content.strip()


def chat_with_tools(*, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                    model: str | None = None, max_tokens: int = 512) -> dict[str, Any]:
    """Return one OpenAI-compatible assistant message, including tool_calls."""
    request = {
        "model": model_name(model),
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    api_key, base_url, timeout = _connection_settings()
    payload = _post_json(f"{base_url}/chat/completions", api_key, request, timeout)
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"DashScope tool response malformed: {_safe_error_payload(payload)}") from exc
    if not isinstance(message, dict):
        raise RuntimeError("DashScope tool response contains no assistant message")
    return message


class _DashScopeHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def _safe_error_payload(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    return text[:1000]


def _post_json(
    endpoint: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    retries: int = 2,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError("DashScope returned a non-object JSON response.")
            return parsed
        except HTTPError as exc:
            raw_error = exc.read().decode("utf-8", errors="replace")
            message = raw_error[:1000] or str(exc.reason)
            if exc.code >= 500 and attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise _DashScopeHTTPError(
                exc.code,
                f"DashScope HTTP {exc.code}: {message}",
            ) from exc
        except URLError as exc:
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Could not reach DashScope: {exc.reason}") from exc
        except TimeoutError as exc:
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise TimeoutError(f"DashScope request timed out after {retries + 1} attempts") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError("DashScope returned invalid JSON.") from exc

    raise RuntimeError("DashScope request failed after retries.")

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import dashscope_client


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return self._body


class DashScopeClientTests(unittest.TestCase):
    def test_missing_key_has_clear_error(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            dashscope_client,
            "DEFAULT_API_KEY_PATH",
            pathlib.Path("/definitely/missing/api.key"),
        ):
            with self.assertRaisesRegex(RuntimeError, "API key was not found"):
                dashscope_client.chat_completion(
                    messages=[{"role": "user", "content": "test"}],
                )

    def test_project_key_file_is_used_when_environment_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            key_path = pathlib.Path(directory) / "api.key"
            key_path.write_text("file-test-key\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
                dashscope_client,
                "DEFAULT_API_KEY_PATH",
                key_path,
            ):
                api_key, _, _ = dashscope_client._connection_settings()
        self.assertEqual(api_key, "file-test-key")

    def test_environment_key_takes_precedence_over_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            key_path = pathlib.Path(directory) / "api.key"
            key_path.write_text("file-test-key\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {"DASHSCOPE_API_KEY": "environment-test-key"}, clear=True
            ), mock.patch.object(
                dashscope_client,
                "DEFAULT_API_KEY_PATH",
                key_path,
            ):
                api_key, _, _ = dashscope_client._connection_settings()
        self.assertEqual(api_key, "environment-test-key")

    def test_default_model_is_qwen38_flash(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(dashscope_client.model_name(), "qwen3.8-flash")

    def test_completion_uses_standard_library_http(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "content": '{"ok":true}',
                    }
                }
            ]
        }
        with mock.patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "test-key",
                "DASHSCOPE_BASE_URL": "https://example.invalid/v1",
            },
            clear=True,
        ), mock.patch.object(
            dashscope_client,
            "urlopen",
            return_value=_FakeResponse(response),
        ) as mocked_urlopen:
            content = dashscope_client.chat_completion(
                messages=[{"role": "user", "content": "test"}],
                model="qwen3.7-plus",
            )

        self.assertEqual(content, '{"ok":true}')
        request = mocked_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")


if __name__ == "__main__":
    unittest.main()

"""OpenAI-compatible multimodal adapter for OpenRouter or a local vLLM server."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import openai

from .base_vlm import BaseVLM, GenerateResponseResult
from src.harnesses.cadquery_agent_v2 import RESPONSE_JSON_SCHEMA


class VLM(BaseVLM):
    def __init__(self, config: dict[str, Any], cache: bool = True):
        normalized = {"backend": "cv2", **config}
        super().__init__(config=normalized, cache=cache)
        self.config = normalized
        self.base_url = self.config.get("base_url", "https://openrouter.ai/api/v1")
        key_env = self.config.get("api_key_env", "OPENROUTER_API_KEY")
        api_key = os.environ.get(key_env) if key_env else self.config.get("local_api_key", "local")
        if not api_key:
            raise ValueError(f"API key not found in environment variable: {key_env}")
        default_headers = {}
        if "openrouter.ai" in self.base_url:
            default_headers = {
                "HTTP-Referer": self.config.get("http_referer", "https://github.com/AutodeskAILab/neuralCAD-Edit"),
                "X-Title": self.config.get("app_title", "neuralCAD-Edit research"),
            }
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers=default_headers or None,
            max_retries=self.config.get("max_retries", 2),
            timeout=self.config.get("api_timeout_seconds", 600),
        )

    @staticmethod
    def _image_data_url(path: str) -> str:
        image_path = Path(path)
        suffix = image_path.suffix.lower()
        media_type = "image/png" if suffix == ".png" else "image/jpeg"
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{media_type};base64,{encoded}"

    def create_messages(self, inputs, sys=None):
        messages = []
        if sys:
            messages.append({"role": "system", "content": str(sys)})
        content = []
        for part in inputs:
            value = str(part)
            if Path(value).suffix.lower() in {".png", ".jpg", ".jpeg"} and Path(value).is_file():
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": self._image_data_url(value)},
                    }
                )
            else:
                content.append({"type": "text", "text": value})
        messages.append({"role": "user", "content": content})
        return messages

    def generate_response(self, messages, output_path=None, return_token_counts=False):
        if self.cache and output_path and Path(output_path).is_file():
            response = json.loads(Path(output_path).read_text(encoding="utf-8"))
            return GenerateResponseResult(
                response_json=response,
                response_text=json.dumps(response),
                token_counts={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                thinking_text="",
            )

        extra_body: dict[str, Any] = dict(self.config.get("extra_body", {}))
        if self.config.get("reasoning_level"):
            if self.config.get("reasoning_api") == "qwen":
                extra_body["reasoning_effort"] = self.config["reasoning_level"]
            else:
                extra_body["reasoning"] = {"effort": self.config["reasoning_level"]}
        if self.config.get("provider"):
            extra_body["provider"] = self.config["provider"]
        create_args: dict[str, Any] = {
            "model": self.config["model"],
            "messages": messages,
        }
        if "temperature" in self.config:
            create_args["temperature"] = self.config["temperature"]
        token_limit = self.config.get("max_tokens", 20000)
        if "openrouter.ai" in self.base_url:
            create_args["max_completion_tokens"] = token_limit
        else:
            create_args["max_tokens"] = token_limit
        for key in ("top_p", "presence_penalty", "frequency_penalty"):
            if key in self.config:
                create_args[key] = self.config[key]
        if self.config.get("structured_outputs", True):
            create_args["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "cadquery_edit_iteration",
                    "strict": True,
                    "schema": RESPONSE_JSON_SCHEMA,
                },
            }
        if extra_body:
            create_args["extra_body"] = extra_body

        completion = self.client.chat.completions.create(**create_args)
        message = completion.choices[0].message
        content = message.content or "{}"
        try:
            response = json.loads(content)
        except json.JSONDecodeError:
            response = content

        if output_path:
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(response, indent=2) if isinstance(response, dict) else str(response),
                encoding="utf-8",
            )

        usage = completion.usage
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", input_tokens + completion_tokens) or 0
        )
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        counts = {
            "input_tokens": input_tokens,
            # OpenRouter reports reasoning as a subset of completion_tokens.
            # Keep visible output and thinking separate to match the benchmark's
            # accounting convention without charging reasoning twice.
            "output_tokens": max(completion_tokens - reasoning_tokens, 0),
            "total_tokens": total_tokens,
        }
        if reasoning_tokens:
            counts["thinking_tokens"] = reasoning_tokens
        cost = getattr(usage, "cost", None)
        if isinstance(cost, (int, float)):
            counts["provider_reported_cost"] = float(cost)

        return GenerateResponseResult(
            response_json=response,
            response_text=content,
            token_counts=counts if return_token_counts else None,
            thinking_text="",
        )

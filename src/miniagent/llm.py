"""LLM 客户端：封装 OpenAI 兼容的 chat completions 接口。

- 使用 openai SDK 作为 HTTP 客户端；
- 网络错误 / 5xx 等暂时性失败自动指数退避重试（0.5s / 1s / 2s，共 3 次重试）；
- 最终失败抛出 LLMError，由 runtime 转为友好错误信息。
"""

from __future__ import annotations

import time
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

from .config import Config

# 重试退避间隔（秒）
RETRY_DELAYS = [0.5, 1.0, 2.0]


class LLMError(Exception):
    """LLM API 调用失败（重试后仍然失败）。"""


class LLMClient:
    """OpenAI 兼容 chat completions 客户端。"""

    def __init__(self, config: Config):
        self.config = config
        # base_url 为空时使用 openai 默认端点（测试环境不会走到）
        self.client = OpenAI(
            base_url=config.llm_base_url or None,
            api_key=config.llm_api_key or "sk-none",
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Any:
        """发起一次 chat completions 请求，返回 OpenAI 原始响应对象。

        tools 为 OpenAI function calling 格式的工具数组（可空）。
        """
        kwargs: dict[str, Any] = {
            "model": self.config.llm_model,
            "messages": messages,
            "max_tokens": self.config.llm_max_tokens,
            "temperature": self.config.llm_temperature,
        }
        if tools:
            kwargs["tools"] = tools

        last_exc: Exception | None = None
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except APIStatusError as e:
                # 4xx 客户端错误不重试，直接失败
                if e.status_code < 500:
                    raise LLMError(f"LLM API 调用失败（HTTP {e.status_code}）：{e}") from e
                last_exc = e
            except APIConnectionError as e:  # 网络错误
                last_exc = e
            except Exception as e:  # 其他异常（超时等）也按暂时性失败处理
                last_exc = e
            if attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])
        raise LLMError(f"LLM API 调用失败（已重试 {len(RETRY_DELAYS)} 次）：{last_exc}")
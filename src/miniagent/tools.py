"""工具注册机制：@tool 装饰器 + ToolRegistry + ToolResult。

- @tool(name, description, parameters) 把普通函数标记为工具；
  parameters 为 JSON Schema（OpenAI function calling 格式）。
- ToolRegistry 负责注册、查找、列表、转换为 OpenAI tools 数组、执行。
- 参数校验失败与执行异常一律返回 ok=False 的 ToolResult，不抛异常。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolResult:
    """工具执行结果。output 统一转成字符串供 LLM 阅读。"""

    ok: bool
    output: str = ""
    error: str | None = None
    duration_ms: int = 0

    @classmethod
    def success(cls, output: Any, duration_ms: int = 0) -> "ToolResult":
        return cls(ok=True, output=str(output), duration_ms=duration_ms)

    @classmethod
    def failure(cls, error: str, duration_ms: int = 0) -> "ToolResult":
        return cls(ok=False, output="", error=str(error), duration_ms=duration_ms)


def tool(
    name: str | None = None,
    description: str = "",
    parameters: dict | None = None,
) -> Callable[[Callable], Callable]:
    """工具装饰器：把普通函数标记为工具。

    name 缺省时取函数名；parameters 为 JSON Schema，缺省为空对象。
    """

    def decorator(func: Callable) -> Callable:
        func._tool_meta = {  # type: ignore[attr-defined]
            "name": name or func.__name__,
            "description": description,
            "parameters": parameters
            or {"type": "object", "properties": {}, "required": []},
        }
        return func

    return decorator


class ToolRegistry:
    """工具注册表。"""

    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}

    def register(self, func: Callable) -> None:
        """注册一个已被 @tool 装饰的函数。"""
        meta = getattr(func, "_tool_meta", None)
        if meta is None:
            raise ValueError(f"函数 {getattr(func, '__name__', func)} 未使用 @tool 装饰器")
        self._tools[meta["name"]] = func

    def get(self, name: str) -> Callable | None:
        """按名称获取工具函数。"""
        return self._tools.get(name)

    def list(self) -> list[Callable]:
        """返回全部已注册工具函数。"""
        return list(self._tools.values())

    def to_openai_tools(self) -> list[dict]:
        """转换为 OpenAI function calling 的 tools 参数数组。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": meta["name"],
                    "description": meta["description"],
                    "parameters": meta["parameters"],
                },
            }
            for meta in (getattr(f, "_tool_meta") for f in self._tools.values())
        ]

    def execute(self, name: str, args: dict) -> ToolResult:
        """执行工具。参数校验失败 / 执行异常都返回 ok=False，不抛异常。"""
        func = self._tools.get(name)
        if func is None:
            return ToolResult.failure(f"未知工具：{name}")
        meta = getattr(func, "_tool_meta")

        # 参数校验
        err = self._validate(meta["parameters"], args)
        if err:
            return ToolResult.failure(err)

        start = time.monotonic()
        try:
            output = func(**args)
        except Exception as e:  # 执行异常 → 错误 ToolResult
            duration_ms = int((time.monotonic() - start) * 1000)
            return ToolResult.failure(f"工具执行异常：{e}", duration_ms)

        duration_ms = int((time.monotonic() - start) * 1000)
        if isinstance(output, ToolResult):
            output.duration_ms = duration_ms
            return output
        return ToolResult.success(output, duration_ms)

    @staticmethod
    def _validate(parameters: dict, args: dict) -> str | None:
        """校验参数：缺 required 字段 / 类型错误时返回错误信息。"""
        props = parameters.get("properties", {})
        for req in parameters.get("required", []) or []:
            if req not in args:
                return f"缺少必填参数：{req}"
        for key, value in args.items():
            if key not in props:
                continue  # 未知参数忽略
            expected = props[key].get("type")
            if expected == "string" and not isinstance(value, str):
                return f"参数 {key} 类型错误：期望 string，实际 {type(value).__name__}"
            if expected == "integer" and not isinstance(value, int):
                return f"参数 {key} 类型错误：期望 integer，实际 {type(value).__name__}"
            if expected == "number" and not isinstance(value, (int, float)):
                return f"参数 {key} 类型错误：期望 number，实际 {type(value).__name__}"
            if expected == "boolean" and not isinstance(value, bool):
                return f"参数 {key} 类型错误：期望 boolean，实际 {type(value).__name__}"
        return None
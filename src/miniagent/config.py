"""配置模块：从环境变量读取配置，返回 dataclass Config。

支持 .env 文件加载（python-dotenv），所有可配置项均以 AGENT_* 或
对应通用环境变量前缀读取，代码中不硬编码任何 key。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# 加载项目根目录的 .env（若存在）
load_dotenv()


def _env(name: str, default: str = "") -> str:
    """读取环境变量，缺省时返回默认值。"""
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


@dataclass
class Config:
    """全局配置。"""

    # ---- LLM ----
    llm_base_url: str = ""  # OpenAI 兼容端点，默认取 $EDA_AI_API_URL
    llm_api_key: str = ""  # API key，默认取 $EDA_AI_API_KEY
    llm_model: str = "qwen-flash"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.3

    # ---- 上下文管理 ----
    context_max_turns: int = 12  # 超过该轮次触发压缩
    context_max_tokens: int = 12000  # 估算 token 超过该值触发压缩
    context_keep_recent_turns: int = 4  # 压缩时保留的最近轮数
    tool_result_max_chars: int = 2000  # 单条工具结果超过该长度截断

    # ---- 运行时 ----
    max_tool_iterations: int = 10  # 单轮对话最大工具循环次数

    # ---- 持久化 ----
    sessions_dir: str = "sessions"

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量构建配置。"""
        return cls(
            llm_base_url=_env("AGENT_LLM_BASE_URL", _env("EDA_AI_API_URL")),
            llm_api_key=_env("AGENT_LLM_API_KEY", _env("EDA_AI_API_KEY")),
            llm_model=_env("AGENT_LLM_MODEL", "qwen-flash"),
            llm_max_tokens=_env_int("AGENT_LLM_MAX_TOKENS", 2048),
            llm_temperature=_env_float("AGENT_LLM_TEMPERATURE", 0.3),
            context_max_turns=_env_int("CONTEXT_MAX_TURNS", 12),
            context_max_tokens=_env_int("CONTEXT_MAX_TOKENS", 12000),
            context_keep_recent_turns=_env_int("CONTEXT_KEEP_RECENT_TURNS", 4),
            tool_result_max_chars=_env_int("TOOL_RESULT_MAX_CHARS", 2000),
            max_tool_iterations=_env_int("MAX_TOOL_ITERATIONS", 10),
            sessions_dir=_env("SESSIONS_DIR", "sessions"),
        )


def get_config() -> Config:
    """便捷入口：获取一份完整配置。"""
    return Config.from_env()
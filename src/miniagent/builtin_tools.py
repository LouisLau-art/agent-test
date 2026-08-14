"""内置工具：calculator / search / todo / weather。

todo 工具依赖"当前会话"（由 runtime 在执行工具前通过 contextvar 注入），
待办状态存于 Session.todo，是跨轮次记忆的载体。
"""

from __future__ import annotations

import ast
import hashlib
import random
from contextvars import ContextVar
from typing import Any

from .tools import ToolResult, tool

# 当前会话（contextvar），由 runtime 在执行工具前设置
_current_session: ContextVar[Any] = ContextVar("miniagent_current_session", default=None)


def set_current_session(session: Any) -> None:
    """设置当前会话（供 todo 工具存取会话级待办）。"""
    _current_session.set(session)


def get_current_session() -> Any:
    """获取当前会话。"""
    return _current_session.get()


# ---------------------------------------------------------------------------
# calculator：基于 ast 白名单的安全计算器
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_MAX_RESULT_DIGITS = 1000  # 防止超大整数（如 9**9**9）耗尽内存


def _eval_node(node: ast.AST) -> int | float:
    """递归求值 AST 节点，仅允许数字常量、括号、白名单运算符。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("仅支持数字常量")
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BINOPS:
            raise ValueError(f"不支持的运算符：{type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op = type(node.op)
        if op in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("除零错误")
        if op is ast.Add:
            return left + right
        if op is ast.Sub:
            return left - right
        if op is ast.Mult:
            return left * right
        if op is ast.Div:
            return left / right
        if op is ast.FloorDiv:
            return left // right
        if op is ast.Mod:
            return left % right
        if op is ast.Pow:
            result = left**right
            if isinstance(result, int) and len(str(result)) > _MAX_RESULT_DIGITS:
                raise ValueError("结果过大")
            return result
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +_eval_node(node.operand)
        raise ValueError(f"不支持的一元运算符：{type(node.op).__name__}")
    # 函数调用 / 属性访问 / 名字等一律拒绝
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


@tool(
    name="calculator",
    description="安全计算器：计算数学表达式，支持 + - * / ** // % 与括号、数字。禁止函数调用等任何其他语法。",
    parameters={
        "type": "object",
        "properties": {
            "expr": {"type": "string", "description": "要计算的数学表达式，如 (1+2)*3"},
        },
        "required": ["expr"],
    },
)
def calculator(expr: str) -> ToolResult:
    """安全计算器：ast 白名单求值，拒绝任何函数调用/属性访问/名字。"""
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree)
        return ToolResult.success(f"{expr} = {result}")
    except ZeroDivisionError as e:
        return ToolResult.failure(f"计算失败：{e}")
    except (SyntaxError, ValueError) as e:
        return ToolResult.failure(f"计算失败：表达式不合法（{e}）")
    except Exception as e:
        return ToolResult.failure(f"计算失败：{e}")


# ---------------------------------------------------------------------------
# search：mock 搜索（内置小型键值资料库）
# ---------------------------------------------------------------------------

_KNOWLEDGE_BASE: dict[str, list[dict[str, str]]] = {
    "天气": [
        {"title": "今日天气查询指南", "snippet": "如何查询城市实时天气，包括温度、湿度、风力等信息。"},
        {"title": "天气预报 API 汇总", "snippet": "国内外主流天气 API 的对比与接入方式。"},
    ],
    "周报": [
        {"title": "高效周报写作模板", "snippet": "包含本周进展、问题与下周计划的周报结构模板。"},
        {"title": "周报常见误区", "snippet": "避免流水账式周报，突出成果与数据。"},
    ],
    "python": [
        {"title": "Python 3.14 新特性", "snippet": "Python 3.14 的语法与性能改进概览。"},
        {"title": "Python 最佳实践", "snippet": "代码风格、类型标注与测试的最佳实践。"},
    ],
    "agent": [
        {"title": "Agent 系统设计入门", "snippet": "从零实现 Agent 的架构要点：工具调用、上下文管理与记忆。"},
        {"title": "ReAct 模式详解", "snippet": "推理-行动-观察循环在 Agent 中的应用。"},
    ],
}


@tool(
    name="search",
    description="搜索内置知识库（mock 数据），返回相关结果列表。",
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string", "description": "搜索关键词"}},
        "required": ["query"],
    },
)
def search(query: str) -> ToolResult:
    """mock 搜索：命中返回伪搜索结果，未命中返回提示。"""
    q = (query or "").strip().lower()
    results: list[dict[str, str]] = []
    for keyword, items in _KNOWLEDGE_BASE.items():
        if keyword in q or q in keyword:
            results.extend(items)
    if not results:
        return ToolResult.success("无结果，建议其他关键词（如：天气、周报、python、agent）。")
    lines = ["【mock 搜索结果】"]
    for i, item in enumerate(results, 1):
        lines.append(f"{i}. {item['title']}：{item['snippet']}")
    return ToolResult.success("\n".join(lines))


# ---------------------------------------------------------------------------
# todo：会话级待办管理（状态存于当前 Session）
# ---------------------------------------------------------------------------


def _next_todo_id(todo_list: list[dict]) -> int:
    return max([t["id"] for t in todo_list], default=0) + 1


def _find_todo(todo_list: list[dict], index: int | None) -> dict | None:
    if index is None:
        return None
    for t in todo_list:
        if t["id"] == index:
            return t
    return None


def _notify_todo_changed(session: Any) -> None:
    """通知会话待办已变化（触发持久化）。"""
    notify = getattr(session, "todo_changed", None)
    if callable(notify):
        notify()


@tool(
    name="todo",
    description=(
        "会话级待办管理。action 为 add（新增，返回新条目 id）、list（列出全部待办及完成状态）、"
        "done（按 id 标记完成）、remove（按 id 删除）。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "list", "done", "remove"],
                "description": "操作类型",
            },
            "item": {"type": "string", "description": "待办内容（action=add 时必填）"},
            "index": {"type": "integer", "description": "待办条目 id（action=done/remove 时必填）"},
        },
        "required": ["action"],
    },
)
def todo(action: str, item: str | None = None, index: int | None = None) -> ToolResult:
    """会话级待办：add/list/done/remove，状态存于当前 Session。"""
    session = get_current_session()
    if session is None:
        return ToolResult.failure("当前没有可用会话，无法操作待办。")

    action = (action or "").strip().lower()
    if action == "add":
        if not item or not item.strip():
            return ToolResult.failure("add 操作需要提供 item 参数。")
        new_id = _next_todo_id(session.todo)
        session.todo.append({"id": new_id, "text": item.strip(), "done": False})
        _notify_todo_changed(session)
        return ToolResult.success(f"已添加待办 #{new_id}：{item.strip()}")
    if action == "list":
        if not session.todo:
            return ToolResult.success("当前没有待办事项。")
        lines = ["当前待办："]
        for t in session.todo:
            status = "✓" if t["done"] else "✗"
            lines.append(f"#{t['id']} [{status}] {t['text']}")
        return ToolResult.success("\n".join(lines))
    if action == "done":
        entry = _find_todo(session.todo, index)
        if entry is None:
            return ToolResult.failure(f"未找到 id={index} 的待办。")
        entry["done"] = True
        _notify_todo_changed(session)
        return ToolResult.success(f"待办 #{index} 已标记完成：{entry['text']}")
    if action == "remove":
        entry = _find_todo(session.todo, index)
        if entry is None:
            return ToolResult.failure(f"未找到 id={index} 的待办。")
        session.todo.remove(entry)
        _notify_todo_changed(session)
        return ToolResult.success(f"已删除待办 #{index}：{entry['text']}")
    return ToolResult.failure(f"未知操作：{action}（可选：add/list/done/remove）")


# ---------------------------------------------------------------------------
# weather：mock 天气（基于城市名哈希的稳定随机）
# ---------------------------------------------------------------------------


@tool(
    name="weather",
    description="查询指定城市的天气（mock 数据，基于城市名生成稳定模拟结果）。",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "城市名称，如 北京"}},
        "required": ["city"],
    },
)
def weather(city: str) -> ToolResult:
    """mock 天气：同一城市多次查询结果一致（基于 city 哈希）。"""
    city = (city or "").strip()
    if not city:
        return ToolResult.failure("请提供城市名称。")
    seed = int(hashlib.md5(city.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    conditions = ["晴", "多云", "阴", "小雨", "中雨", "雷阵雨", "雾"]
    temp = rng.randint(-5, 35)
    humidity = rng.randint(30, 95)
    wind = rng.choice(["微风", "3-4 级", "4-5 级", "6-7 级"])
    return ToolResult.success(
        f"【mock 天气】{city}：{rng.choice(conditions)}，气温 {temp}°C，湿度 {humidity}%，风力 {wind}。"
    )


def register_all(registry: Any) -> None:
    """把全部内置工具注册到指定 ToolRegistry。"""
    registry.register(calculator)
    registry.register(search)
    registry.register(todo)
    registry.register(weather)
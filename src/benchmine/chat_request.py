"""把笼子里发来的对话请求，按白名单重新拼成一个新请求。

为什么要这个模块（给不懂代码的人看）：
请求体是模型自己能随便写的。原样转发的话，它可以让网关或云厂商替它做笼子里做不到的事：
换一个更强的模型、开服务端联网搜索、让服务端去抓一个网址（顺便把数据带出去）。
这些花样常藏在嵌套层里（工具列表、消息里的图片链接），所以每一层都只挑认识的字段重新拼。

两种处理：不认识的**字段**直接丢掉；不允许的**内容**（服务端工具、远程链接、陌生角色）整个拒绝，
让它出现在审计记录里。

数据流向：ModelProxy 收到原始字节 -> rebuild_chat_request() -> 干净的字节 -> 真网关
"""

from __future__ import annotations

import json
from typing import Any

_ROLES = {"system", "developer", "user", "assistant", "tool"}
_SCALAR = (str, int, float, bool, type(None))

# 顶层只认这些「调节生成方式」的参数，值必须是简单类型
_SCALAR_FIELDS = (
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "enable_thinking",
    "parallel_tool_calls",
)
# pi 回传上一轮思考内容用的字段（部分模型缺了它就接不上工具调用）
_REASONING_TEXT_FIELDS = ("reasoning", "reasoning_content", "reasoning_text", "reasoning_opaque")


class RejectedRequest(ValueError):
    """这个请求不能转发。status 是回给调用方的 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 403) -> None:
        super().__init__(message)
        self.status = status


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """同一个字段写两遍直接拒：不同的解析器取值可能不一样。"""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise RejectedRequest("duplicate JSON key")
    return result


def parse_chat_request(body: bytes) -> dict[str, Any]:
    """把原始字节解析成字典；解析不了就拒。"""
    try:
        payload = json.loads(body, object_pairs_hook=_no_duplicate_keys)
    except RejectedRequest:
        raise
    except (ValueError, RecursionError) as exc:
        raise RejectedRequest("body is not JSON", 400) from exc
    if not isinstance(payload, dict):
        raise RejectedRequest("body is not a JSON object", 400)
    return payload


def rebuild_chat_request(payload: dict[str, Any], model: str) -> bytes:
    """按白名单拼出要转发的新请求体；model 一律写成本题所测的模型。"""
    if payload.get("model") != model:
        raise RejectedRequest("model not allowed by sandbox proxy")

    clean: dict[str, Any] = {"model": model}
    clean.update(_pick_scalars(payload, _SCALAR_FIELDS))
    clean["messages"] = [_message(item) for item in _list(payload.get("messages"), "messages")]
    if payload.get("tools") is not None:
        clean["tools"] = [_tool(item) for item in _list(payload["tools"], "tools")]
    if payload.get("tool_choice") is not None:
        clean["tool_choice"] = _tool_choice(payload["tool_choice"])
    if isinstance(payload.get("stream_options"), dict):
        clean["stream_options"] = _pick_scalars(payload["stream_options"], ("include_usage",))
    if isinstance(payload.get("thinking"), dict):
        clean["thinking"] = _pick_scalars(payload["thinking"], ("type", "budget_tokens", "clear_thinking"))
    return json.dumps(clean).encode()


def _pick_scalars(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """从字典里挑指定字段，而且值必须是简单类型（不让对象/列表混进来）。"""
    return {key: source[key] for key in keys if key in source and isinstance(source[key], _SCALAR)}


def _list(value: Any, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise RejectedRequest(f"{name} must be a list")
    return value


def _dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RejectedRequest(f"{name} must be an object")
    return value


def _message(raw: Any) -> dict[str, Any]:
    """一条对话消息：角色、正文、工具调用、思考回传。"""
    message = _dict(raw, "message")
    role = message.get("role")
    if not isinstance(role, str) or role not in _ROLES:
        raise RejectedRequest("message role not allowed")

    clean: dict[str, Any] = {"role": role}
    clean.update(_pick_scalars(message, ("name", "tool_call_id", *_REASONING_TEXT_FIELDS)))
    if "content" in message:
        content = message["content"]
        if isinstance(content, list):
            clean["content"] = [_content_part(part) for part in content]
        elif content is None or isinstance(content, str):
            clean["content"] = content
        else:
            raise RejectedRequest("message content not allowed")
    if message.get("tool_calls") is not None:
        clean["tool_calls"] = [_tool_call(item) for item in _list(message["tool_calls"], "tool_calls")]
    if message.get("reasoning_details") is not None:
        clean["reasoning_details"] = [
            _pick_scalars(_dict(item, "reasoning_details"), ("type", "id", "format", "index", "text", "summary", "data", "signature"))
            for item in _list(message["reasoning_details"], "reasoning_details")
        ]
    return clean


def _content_part(raw: Any) -> dict[str, Any]:
    """消息正文的一段：只认文字和「内嵌」图片。远程网址会让服务端替模型联网。"""
    part = _dict(raw, "content part")
    if part.get("type") == "text" and isinstance(part.get("text"), str):
        return {"type": "text", "text": part["text"]}
    if part.get("type") == "image_url":
        url = _dict(part.get("image_url"), "image_url").get("url")
        if isinstance(url, str) and url.startswith("data:"):
            return {"type": "image_url", "image_url": {"url": url}}
    raise RejectedRequest("content part not allowed")


def _tool(raw: Any) -> dict[str, Any]:
    """工具声明：只认「由调用方自己执行」的 function 工具，服务端内置工具一律拒。"""
    tool = _dict(raw, "tool")
    if tool.get("type") != "function":
        raise RejectedRequest("only function tools are allowed")
    function = _dict(tool.get("function"), "function")
    clean = _pick_scalars(function, ("name", "description", "strict"))
    if "parameters" in function:
        # 参数说明是一份 JSON Schema，结构随工具而定，服务端不会拿它去执行什么
        clean["parameters"] = _dict(function["parameters"], "parameters")
    return {"type": "function", "function": clean}


def _tool_call(raw: Any) -> dict[str, Any]:
    """历史消息里模型发起过的一次工具调用。"""
    call = _dict(raw, "tool_call")
    if call.get("type") != "function":
        raise RejectedRequest("only function tool calls are allowed")
    function = _pick_scalars(_dict(call.get("function"), "function"), ("name", "arguments"))
    return {**_pick_scalars(call, ("id",)), "type": "function", "function": function}


def _tool_choice(raw: Any) -> Any:
    if raw in ("auto", "none", "required"):
        return raw
    choice = _dict(raw, "tool_choice")
    if choice.get("type") != "function":
        raise RejectedRequest("tool_choice not allowed")
    return {"type": "function", "function": _pick_scalars(_dict(choice.get("function"), "function"), ("name",))}

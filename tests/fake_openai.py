"""本地假的 OpenAI 协议端点：不需要 API Key 就能让真实的 Agno Agent 跑完整个工具调用循环。

用法：给它一个"脚本"——每次收到 /v1/chat/completions 请求，按顺序弹出一个回复。
回复要么是一组工具调用，要么是最终文字（可带 reasoning_content）。同时记下收到的全部请求，
测试可以检查 Agno 到底把哪些工具、哪些历史消息发给了模型。
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def tool_calls(*calls: tuple[str, dict]) -> dict:
    """脚本里的一步：模型决定调用若干工具，calls = [(函数名, 参数字典), ...]。"""
    return {"tool_calls": calls}


def final(content: str, reasoning: str = "") -> dict:
    """脚本里的最后一步：模型给出最终回答。"""
    return {"content": content, "reasoning": reasoning}


def _message(step: dict) -> tuple[dict, str]:
    if "tool_calls" in step:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
                for i, (name, args) in enumerate(step["tool_calls"])
            ],
        }
        return message, "tool_calls"
    message = {"role": "assistant", "content": step["content"]}
    if step.get("reasoning"):
        message["reasoning_content"] = step["reasoning"]
    return message, "stop"


class FakeOpenAI:
    """with FakeOpenAI(script) as fake: ... fake.base_url / fake.requests（port=0 表示自动选空闲端口）"""

    def __init__(self, script: list[dict], port: int = 0):
        self.script = list(script)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server 约定的方法名
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if not outer.script:
                    self.send_error(500, "fake script exhausted")
                    return
                message, reason = _message(outer.script.pop(0))
                payload = json.dumps(
                    {
                        "id": "fake",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body.get("model", "fake"),
                        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *_):  # 测试输出保持干净
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self) -> "FakeOpenAI":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_) -> None:
        self.server.shutdown()
        self.server.server_close()

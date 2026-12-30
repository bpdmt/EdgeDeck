"""Mock 云端 OpenAI 兼容端点，用于验证端云路由（无真实云 API Key 时）。支持 stream=true 的 SSE。"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        return

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        msgs = body.get("messages", [])
        user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        text = f"[云端mock] 收到 {len(user)} 字，回答：{user[:24]}"
        # T28：模拟真实云端返回 usage（prompt 12 / completion 8 / total 20）
        usage = {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        if "[FAIL]" in user:
            data = json.dumps({"error": {"message": "mock cloud injected 500"}}, ensure_ascii=False).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if "[SLOW]" in user:
            time.sleep(5.0)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            cid = "chatcmpl-mock-cloud"
            for i in range(0, len(text), 4):
                time.sleep(0.03)
                chunk = {"id": cid, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"content": text[i:i + 4]}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            if (body.get("stream_options") or {}).get("include_usage"):
                final = {"id": cid, "object": "chat.completion.chunk", "choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        time.sleep(0.2)
        out = {
            "id": "chatcmpl-mock-cloud",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage,
        }
        data = json.dumps(out, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    print("mock cloud on 127.0.0.1:9999", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 9999), H).serve_forever()
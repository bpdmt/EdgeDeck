"""验证积压溢出动态路由：单发走本地；并发 3 条时排队 ≥ 阈值的那条溢出云端（不占本地 worker）。"""
import json
import threading
import urllib.request

URL = "http://127.0.0.1:8099"


def post(path: str, obj: dict) -> dict:
    d = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"{URL}{path}", data=d, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    r1 = post("/api/chat", {"system": "你是本地桌面 Agent 系统。回答必须简洁。", "prompt": "单发一条，期望 local", "agent": "solo"})
    print("SOLO provider=", r1["provider"])
    res = []

    def go(i):
        res.append(post("/api/chat", {"system": "你是本地桌面 Agent 系统。回答必须简洁。", "prompt": f"并发短问题{i}", "agent": f"c{i}"}))

    ths = [threading.Thread(target=go, args=(i,)) for i in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    print("CONCURRENT providers=", sorted((r["agent"], r["provider"], r.get("fallback")) for r in res))
    with urllib.request.urlopen(f"{URL}/api/stats") as r:
        print("counts=", json.loads(r.read().decode())["routing"]["counts"])


if __name__ == "__main__":
    main()
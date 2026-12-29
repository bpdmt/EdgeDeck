"""端云路由测试：auto 短→本地、auto 长→云端、route=cloud 云端不可达→回退本地、流式走云端。"""
import argparse
import json
import urllib.request


def post(url: str, obj: dict) -> dict:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    args = ap.parse_args()
    sys_short = "你是本地桌面 Agent 系统。回答必须简洁。"
    long_prompt = "请根据以下材料回答问题：" + ("ALM-2003 值班手册：P1 告警 5 分钟内响应，P2 30 分钟，发布检查需灰度 10% 观察 15 分钟。" * 12) + " 问：P1 告警多久响应？"
    print("1) auto 短提示（期望 local）:", json.dumps(post(f"{args.url}/api/chat", {"system": sys_short, "prompt": "什么是任务池？", "agent": "r1"}), ensure_ascii=False)[:220])
    print("2) auto 长提示（期望 cloud）:", json.dumps(post(f"{args.url}/api/chat", {"system": sys_short, "prompt": long_prompt, "agent": "r2"}), ensure_ascii=False)[:260])
    print("3) 强制 route=cloud（云端不可达期望回退 local）:", json.dumps(post(f"{args.url}/api/chat", {"system": sys_short, "prompt": "什么是前缀缓存？", "agent": "r3", "route": "cloud"}), ensure_ascii=False)[:260])
    print("4) 强制 route=local:", json.dumps(post(f"{args.url}/api/chat", {"system": sys_short, "prompt": "什么是 KV 缓存？", "agent": "r4", "route": "local"}), ensure_ascii=False)[:200])
    # 5) 流式（强制 cloud）——按行读 SSE
    data = json.dumps({"system": sys_short, "prompt": "流式问题：什么是端云协同？", "agent": "r5", "route": "cloud"}).encode("utf-8")
    req = urllib.request.Request(f"{args.url}/api/chat/stream", data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    events = []
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                try:
                    events.append(json.loads(line[5:].strip()))
                except Exception:
                    pass
    print("5) 流式 route=cloud 事件:", json.dumps([e.get("event") or "chunk" for e in events], ensure_ascii=False), "done.result.provider=", (events[-1].get("result") or {}).get("provider") if events else None)
    # 6) stats
    with urllib.request.urlopen(f"{args.url}/api/stats", timeout=10) as r:
        s = json.loads(r.read().decode("utf-8"))
    print("6) stats.routing:", json.dumps(s.get("routing"), ensure_ascii=False))


if __name__ == "__main__":
    main()
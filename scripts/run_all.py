"""T30 一键复现：自动拉起 mock 云端与 EdgeDeck 服务，依次跑回归 / Phase-2 新特性 / 端云压测，收口 results/run_all.json。

用法（在仓库根目录）：
    .venv\\Scripts\\python.exe scripts\\run_all.py                     # 默认 gpu + 三套全跑
    .venv\\Scripts\\python.exe scripts\\run_all.py --backend cpu       # CPU 后端（慢，仅冒烟）
    .venv\\Scripts\\python.exe scripts\\run_all.py --suites regression,phase2
每个 suite 用独立 env 重启服务，跑完自动关闭。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# 公共端云环境（与 T19/T21 一致）
CLOUD_ENV = {
    "EDGE_CLOUD_BASE_URL": "http://127.0.0.1:9999/v1",
    "EDGE_CLOUD_TIMEOUT_S": "1.5",
    "EDGE_ROUTE": "auto",
    "EDGE_ROUTE_QUEUE_THRESHOLD": "2",
    "EDGE_CLOUD_FALLBACK": "1",
}
SUITES = {
    "regression": {"script": "run_regression.py", "env": {"EDGE_CB_FAIL_THRESHOLD": "100"}},
    "phase2": {"script": "test_phase2.py", "env": {
        "EDGE_WORKERS": "1", "EDGE_CB_FAIL_THRESHOLD": "2", "EDGE_CB_COOLDOWN_S": "3",
        "EDGE_YIELD_GRACE_S": "1.0", "EDGE_YIELD_MAX": "2", "EDGE_CLOUD_PRICE_IN": "2", "EDGE_CLOUD_PRICE_OUT": "8",
    }},
    "stress": {"script": "stress_routing.py", "env": {"EDGE_CB_FAIL_THRESHOLD": "100"}},
}


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 120.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if json.loads(r.read().decode("utf-8")).get("backend"):
                    return round(time.perf_counter() - t0, 2)
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    raise TimeoutError("server not ready")


def wait_port(url: str, timeout: float = 15.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except urllib.error.HTTPError:
            return
        except Exception:  # noqa: BLE001
            time.sleep(0.2)


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--suites", default="regression,phase2,stress")
    args = ap.parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in SUITES:
            raise SystemExit(f"unknown suite {s}; choose from {list(SUITES)}")

    RESULTS.mkdir(exist_ok=True)
    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": args.backend, "port": args.port, "suites": {}}

    # 1) mock 云端（9999）
    mock = subprocess.Popen([sys.executable, "scripts/mock_cloud.py"], cwd=str(ROOT), env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_port("http://127.0.0.1:9999/")
    server = None
    try:
        for name in suites:
            spec = SUITES[name]
            env = os.environ.copy()
            env.update(CLOUD_ENV)
            env.update({"EDGE_BACKEND": args.backend, "EDGE_PORT": str(args.port), "PYTHONIOENCODING": "utf-8"})
            env.update(spec["env"])
            server = subprocess.Popen([sys.executable, "-m", "edge_deck.server"], cwd=str(ROOT), env=env,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t0 = time.perf_counter()
            try:
                startup = wait_ready(f"http://127.0.0.1:{args.port}/api/stats", server)
                r = subprocess.run([sys.executable, f"scripts/{spec['script']}"], cwd=str(ROOT), env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                   capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
                out_file = {"regression": "regression.json", "phase2": "phase2_features.json", "stress": "stress_routing.json"}[name]
                p = RESULTS / out_file
                data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
                report["suites"][name] = {"rc": r.returncode, "pass": bool(data.get("pass")), "startup_s": startup,
                                          "elapsed_s": round(time.perf_counter() - t0, 1),
                                          "failed_checks": [k for k, v in (data.get("checks") or {}).items() if not v]}
            except Exception as e:  # noqa: BLE001
                report["suites"][name] = {"rc": -1, "pass": False, "error": f"{type(e).__name__}: {e}"}
            finally:
                stop(server)
                server = None
                time.sleep(0.5)
    finally:
        stop(server)
        stop(mock)

    report["pass"] = all(v.get("pass") for v in report["suites"].values()) and len(report["suites"]) == len(suites)
    (RESULTS / "run_all.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()

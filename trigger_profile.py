#!/usr/bin/env python3
"""在 vLLM 容器里运行一次，例如 python3 watch_profile.py --bs 2 --duration 5 --decode"""

import argparse
import math
import signal
import sys
import time
from threading import Event
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from prometheus_client.parser import text_fd_to_metric_families

RUN = "vllm:num_requests_running"
WAIT = "vllm:num_requests_waiting"
FIRST = "vllm:time_to_first_token_seconds_count"
DONE = "vllm:e2e_request_latency_seconds_count"
GEN = "vllm:generation_tokens_total"


def log(message):
    print(time.strftime("[%H:%M:%S]"), message, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--bs", type=int, default=2, help="每个被监听的 DP 的运行请求数，要求恰好相等")
    p.add_argument("--duration", type=float, default=5, help="start_profile 返回成功后等待的秒数")
    p.add_argument("--dp", type=int, default=8, help="DP 数，默认同时检查 0 到 DP-1")
    p.add_argument("--rank", type=int, help="仅检查此 DP 的触发条件，采集范围仍是全服务")
    p.add_argument("--decode", action="store_true", help="额外检查无排队、已出首 token 的活跃请求数和输出增长")
    p.add_argument("--stable", type=float, default=0, help="触发条件至少连续满足多少秒")
    p.add_argument("--interval", type=float, default=0.5, help="轮询间隔秒数")
    p.add_argument("--timeout", type=float, default=1800, help="最多等待触发多少秒，超时不采集")
    p.add_argument("--url", default="http://127.0.0.1:18090", help="vLLM 服务根地址")
    p.add_argument("--metrics-url", help="独立的指标地址，缺省用服务根地址加 /metrics")
    p.add_argument("--model", default="glm-5", help="指标的 model_name 标签")
    a = p.parse_args()
    if a.bs <= 0 or a.dp <= 0 or (a.rank is not None and not 0 <= a.rank < a.dp):
        p.error("要求 bs > 0、dp > 0、0 <= rank < dp")
    if not all(math.isfinite(x) and x > 0 for x in (a.duration, a.interval, a.timeout)):
        p.error("duration、interval、timeout 必须是正数")
    if not math.isfinite(a.stable) or a.stable < 0 or a.stable >= a.timeout:
        p.error("要求 0 <= stable < timeout")
    a.url = a.url.rstrip("/")
    a.metrics_url = a.metrics_url or a.url + "/metrics"
    return a


def read_metrics(http, a, ranks, timeout):
    names = (RUN, WAIT, FIRST, DONE, GEN) if a.decode else (RUN,)
    prefixes = tuple(name + "{" for name in names)
    rows = {rank: {} for rank in ranks}
    with http.open(a.metrics_url, timeout=timeout) as resp:
        lines = resp.read().decode().splitlines()
    # 只解析需要的采样行，跳过 HELP、TYPE 以及大量直方图分桶。
    for family in text_fd_to_metric_families(line for line in lines if line.startswith(prefixes)):
        for s in family.samples:
            rank = s.labels.get("engine")
            if s.labels.get("model_name") != a.model or rank not in rows:
                continue
            if s.name in rows[rank] or not math.isfinite(s.value) or s.value < 0 or s.value != int(s.value):
                raise ValueError(f"DP{rank} 指标 {s.name} 重复或无效，已取消触发")
            rows[rank][s.name] = int(s.value)
    for rank, row in rows.items():
        for name in names:
            if name not in row:
                raise ValueError(f'缺少 {name}{{engine="{rank}",model_name="{a.model}"}}，请检查 {a.metrics_url}')
    return {key: [row[key] for row in rows.values()] for key in names}


def wait_for_batch(http, a):
    ranks = [str(a.rank)] if a.rank is not None else list(map(str, range(a.dp)))
    target = [a.bs] * len(ranks)
    log(f"监听 {a.metrics_url}，DP={','.join(ranks)}，每卡 BS={a.bs}，decode={a.decode}")
    deadline = time.monotonic() + a.timeout
    previous = since = baseline = None
    next_log = 0
    while (remaining := deadline - time.monotonic()) > 0:
        m = read_metrics(http, a, ranks, min(10, remaining))
        now = time.monotonic()
        if now >= deadline:
            break
        ok = m[RUN] == target
        status = f"running={m[RUN]}"
        if a.decode:
            # 同一轮无取消、无抢占的请求中，累计出首 token 数减累计结束数近似当前 decode 数。
            active = [f - d for f, d in zip(m[FIRST], m[DONE], strict=True)]
            ok = ok and not any(m[WAIT]) and active == target
            status += f" waiting={m[WAIT]} decode估计={active}"
        if status != previous or now >= next_log:
            log(status)
            previous, next_log = status, now + 10
        if not ok:
            since = None
        elif since is None or (a.decode and m[FIRST] != baseline[FIRST]):
            since, baseline = now, m
        if since is not None and now - since >= a.stable:
            if not a.decode or all(new > old for new, old in zip(m[GEN], baseline[GEN], strict=True)):
                return
        time.sleep(min(a.interval, deadline - now))
    raise TimeoutError(f"{a.timeout:g} 秒内未满足条件，未启动采集")


def main():
    a = parse_args()
    http = build_opener(ProxyHandler({}))
    wait_for_batch(http, a)
    start = a.url + "/start_profile"
    stop = a.url + "/stop_profile"
    # 即使在等待 start 响应时按下 Ctrl+C，也先确认启动成功，再发出停止请求。
    cancel = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: cancel.set())
    log(f"条件满足，POST {start}，采集范围为整个服务")
    try:
        with http.open(Request(start, method="POST"), timeout=120):
            pass
    except HTTPError:
        raise
    except OSError:
        log(f"未收到启动结果，请确认服务状态。若已启动，可手动执行 curl -X POST {stop}")
        raise
    try:
        log(f"启动接口已返回成功，{a.duration:g} 秒后发出停止请求")
        cancel.wait(a.duration)
    finally:
        log(f"POST {stop}，等待服务端处理")
        try:
            with http.open(Request(stop, method="POST"), timeout=600):
                pass
        except OSError:
            log(f"停止未确认，请检查服务端日志。必要时执行 curl -X POST {stop}")
            raise
        log("停止接口已返回成功，请到服务端 torch_profiler_dir 查看文件")
    if cancel.is_set():
        sys.exit("收到中断信号，采集时长可能不足")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断")
    except HTTPError as e:
        sys.exit(f"{e.url} 返回 HTTP {e.code} {e.read(300).decode(errors='replace')}")
    except (OSError, ValueError) as e:
        sys.exit(f"运行失败，{e}")

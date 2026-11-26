#!/usr/bin/env python3
"""lanbench: measure a model sliced across machines with llama.cpp RPC.

Standard library only. It talks to a running `llama-server` over HTTP (streaming /completion), so it
works the same for one machine, a split over several machines, and any other server with that API.

  lanbench.py net     --host H [--iperf]            ping (and iperf3) statistics to a worker host
  lanbench.py bench   --url U | --launch CMD ...    time to first token, decode speed, streams, bytes on the wire
  lanbench.py killtest --url U --kill-cmd CMD       does a running answer survive losing a worker
  lanbench.py compare A.jsonl B.jsonl               do two runs produce the same greedy text
  lanbench.py report  FILE.jsonl ...                markdown table of the runs

See README.md for the experiment this serves (plan/2026-11-25-lan-slicing-experiment.md).
"""
import argparse
import http.client
import json
import os
import platform
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse

SEED = 1
FILLER = ("The committee reviewed the quarterly figures, compared them with the plan, and noted that "
          "shipments rose in the north while costs fell in the south. ")


# ---------------------------------------------------------------- helpers

def pct(values, q):
    """q-th percentile (0..100) by linear interpolation; None for an empty list."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def make_prompt(tokens):
    """A deterministic prompt of roughly `tokens` tokens (about 4 characters per token)."""
    text = ""
    while len(text) < tokens * 4:
        text += FILLER
    return text[: tokens * 4] + "\n\nSummarise the report above in detail:\n"


def split_url(url):
    u = urllib.parse.urlparse(url)
    return u.hostname, u.port or 80


def iface_bytes(iface):
    """(received, sent) byte counters of a network interface, or None when unreadable."""
    try:
        if platform.system() == "Linux":
            base = f"/sys/class/net/{iface}/statistics/"
            return int(open(base + "rx_bytes").read()), int(open(base + "tx_bytes").read())
        lines = subprocess.run(["netstat", "-ib", "-I", iface], capture_output=True, text=True, timeout=10).stdout.splitlines()
        header = lines[0].split()  # Name Mtu Network Address Ipkts Ierrs Ibytes Opkts Oerrs Obytes Coll
        for line in lines[1:]:
            cols = line.split()
            if len(cols) >= 9 and cols[2].startswith("<Link#"):
                shift = len(cols) - len(header)  # the Address column is empty on some interfaces
                return int(cols[header.index("Ibytes") + shift]), int(cols[header.index("Obytes") + shift])
    except Exception:
        return None
    return None


def proc_bytes(pid):
    """(received, sent) bytes of one process from nettop (macOS), or None.

    Unlike interface counters, this excludes the machine's other traffic, so it isolates what the
    launched llama-server sends to its RPC workers (plus a few hundred bytes per token of local HTTP).
    """
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.run(["nettop", "-P", "-L", "1", "-n", "-x", "-J", "bytes_in,bytes_out"],
                             capture_output=True, text=True, timeout=30).stdout
        for line in out.splitlines():
            name, _, rest = line.partition(",")
            if name.rsplit(".", 1)[-1] == str(pid):
                bi, bo = rest.split(",")[:2]
                return int(bi), int(bo)
    except Exception:
        return None
    return None


def processed_tokens(results):
    """Prompt plus generated tokens the server reports for a set of requests, or None."""
    t = [r.get("server_timings") or {} for r in results]
    if not all("prompt_n" in x and "predicted_n" in x for x in t):
        return None
    return sum(x["prompt_n"] + x["predicted_n"] for x in t)


# ---------------------------------------------------------------- one streamed request

def stream_completion(host, port, prompt, n_predict, timeout=600, on_token=None):
    """Stream one greedy completion from llama-server /completion; return a result dict.

    A dropped connection or an HTTP error does not raise: the dict then has completed=False and error set,
    with the tokens received so far, so a killed worker is a measurement and not a crash.
    """
    # ignore_eos: always generate n_predict tokens, so a model that stops early on the synthetic prompt still gets timed
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": SEED,
                       "stream": True, "cache_prompt": False, "ignore_eos": True})
    times, pieces, ids, timings, error = [], [], [], None, None
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(200)!r}")
        stopped = False
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                stopped = True
                break
            obj = json.loads(payload)
            ids.extend(obj.get("tokens") or [])  # streamed chunks carry the generated token ids
            if obj.get("content"):
                times.append(time.perf_counter() - t0)
                pieces.append(obj["content"])
                if on_token:
                    on_token(len(times))
            if obj.get("stop"):
                timings = obj.get("timings")
                stopped = True
                break
        if not stopped:
            error = "connection closed before the answer finished"
    except Exception as exc:  # a lost worker usually shows up here
        error = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()
    end = time.perf_counter() - t0
    itl = [(b - a) * 1000.0 for a, b in zip(times, times[1:])]
    decode_tps = None
    if len(times) > 1 and times[-1] > times[0]:
        decode_tps = (len(times) - 1) / (times[-1] - times[0])
    return {
        "completed": error is None, "error": error, "tokens": len(times),
        "ttft_ms": times[0] * 1000.0 if times else None, "total_s": end,
        "decode_tps": decode_tps, "itl_p50_ms": pct(itl, 50), "itl_p95_ms": pct(itl, 95),
        "itl_max_ms": max(itl) if itl else None, "text": "".join(pieces), "ids": ids, "server_timings": timings,
    }


# ---------------------------------------------------------------- server lifecycle

def wait_health(host, port, seconds=300):
    deadline = time.time() + seconds
    while time.time() < deadline:
        c = http.client.HTTPConnection(host, port, timeout=5)
        try:
            c.request("GET", "/health")
            r = c.getresponse()
            if r.status == 200 and b"ok" in r.read().lower():
                return True
        except Exception:
            pass
        finally:
            c.close()
        time.sleep(1)
    return False


def launch_server(cmd, log=None):
    """Start llama-server; its output goes to `log` (it names the devices and the per-device buffer sizes)."""
    sink = open(log, "a") if log else subprocess.DEVNULL
    return subprocess.Popen(shlex.split(cmd), stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)


def stop_server(proc):
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)


def server_version(cmd_hint="llama-server"):
    try:
        out = subprocess.run([cmd_hint, "--version"], capture_output=True, text=True, timeout=20)
        return (out.stdout + out.stderr).strip().splitlines()[0]
    except Exception:
        return None


# ---------------------------------------------------------------- bench

def run_streams(host, port, prompt, n_predict, streams):
    """Run `streams` identical requests at once; return per-request results and the wall time."""
    results = [None] * streams

    def work(i):
        results[i] = stream_completion(host, port, prompt, n_predict)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(streams)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, time.perf_counter() - t0


def cmd_bench(a):
    proc = None
    if a.launch:
        proc = launch_server(a.launch, a.server_log)
        host, port = split_url(a.url or f"http://127.0.0.1:{a.port}")
    else:
        host, port = split_url(a.url)
    try:
        if not wait_health(host, port, a.health_wait):
            print("server did not become healthy", file=sys.stderr)
            return 2
        prompt = make_prompt(a.prompt_tokens)
        meta = {
            "label": a.label, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
            "server_version": server_version(a.server_bin), "launch": a.launch, "url": a.url,
            "prompt_tokens_asked": a.prompt_tokens, "n_predict": a.n_predict, "load_avg": os.getloadavg()[0],
            "note": a.note,
        }
        if a.warmup:
            stream_completion(host, port, make_prompt(64), 16)
        out = open(a.out, "a")
        for streams in [int(s) for s in a.streams.split(",")]:
            for rep in range(a.repeats):
                before = iface_bytes(a.iface) if a.iface else None
                pbefore = proc_bytes(proc.pid) if proc else None
                results, wall = run_streams(host, port, prompt, a.n_predict, streams)
                pafter = proc_bytes(proc.pid) if proc else None
                after = iface_bytes(a.iface) if a.iface else None
                toks = sum(r["tokens"] for r in results)
                ptoks = processed_tokens(results)
                rec = dict(meta, streams=streams, repeat=rep, wall_s=wall, tokens_total=toks,
                           processed_tokens=ptoks, aggregate_tps=toks / wall if wall else None, results=results)
                if before and after:
                    rec["iface"] = a.iface
                    rec["bytes_in"], rec["bytes_out"] = after[0] - before[0], after[1] - before[1]
                    if toks:
                        rec["bytes_per_token"] = (rec["bytes_in"] + rec["bytes_out"]) / toks
                if pbefore and pafter:
                    rec["proc_bytes_in"], rec["proc_bytes_out"] = pafter[0] - pbefore[0], pafter[1] - pbefore[1]
                    if ptoks:
                        rec["proc_bytes_per_processed_token"] = (rec["proc_bytes_in"] + rec["proc_bytes_out"]) / ptoks
                out.write(json.dumps(rec) + "\n")
                out.flush()
                r0 = results[0]
                print(f"streams={streams} rep={rep} ttft={r0['ttft_ms'] and round(r0['ttft_ms'])}ms "
                      f"decode={r0['decode_tps'] and round(r0['decode_tps'], 2)}/s "
                      f"aggregate={rec['aggregate_tps'] and round(rec['aggregate_tps'], 2)}/s "
                      f"completed={all(r['completed'] for r in results)}")
        out.close()
    finally:
        stop_server(proc)
    return 0


# ---------------------------------------------------------------- killtest

def cmd_killtest(a):
    host, port = split_url(a.url)
    if not wait_health(host, port, a.health_wait):
        print("server did not become healthy", file=sys.stderr)
        return 2
    fired = {}

    def on_token(n):
        if n == a.after_tokens and "t" not in fired:
            fired["t"] = time.perf_counter()
            fired["rc"] = subprocess.run(a.kill_cmd, shell=True, capture_output=True, text=True, timeout=60).returncode

    t_start = time.perf_counter()
    r = stream_completion(host, port, make_prompt(a.prompt_tokens), a.n_predict, timeout=a.timeout, on_token=on_token)
    rec = {"kind": "killtest", "label": a.label, "kill_cmd": a.kill_cmd, "after_tokens": a.after_tokens,
           "kill_fired": "t" in fired, "kill_rc": fired.get("rc"), "tokens_total": r["tokens"],
           "tokens_after_kill": max(0, r["tokens"] - a.after_tokens), "completed": r["completed"], "error": r["error"],
           "seconds_from_kill_to_end": (t_start + r["total_s"] - fired["t"]) if "t" in fired else None}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    verdict = "finished" if r["completed"] else "aborted"
    print(f"kill after {a.after_tokens} tokens: answer {verdict}; {r['tokens']} tokens received; error={r['error']}")
    return 0


# ---------------------------------------------------------------- recover

def cmd_recover(a):
    """Cairn-style recovery over llama.cpp RPC, driven from outside the server.

    llama.cpp aborts the whole server when an RPC worker drops (RPC_STATUS_ASSERT in ggml-rpc.cpp), so the
    supervisor keeps the committed history instead: kill a worker after N tokens, move to a spare (a restarted
    server on a warm spare worker, or a hot standby server), replay prompt + received token ids, and resume.
    """
    host, port = split_url(a.url)
    prompt = make_prompt(a.prompt_tokens)
    fired = {}

    def on_token(n):
        if n == a.after_tokens and "t" not in fired:
            fired["t"] = time.perf_counter()
            fired["rc"] = subprocess.run(a.kill_cmd, shell=True, capture_output=True, text=True, timeout=60).returncode

    proc = launch_server(a.launch, a.server_log) if a.launch else None
    try:
        if not wait_health(host, port, a.health_wait):
            print("primary server did not become healthy", file=sys.stderr)
            return 2
        first = stream_completion(host, port, prompt, a.n_predict, timeout=a.timeout, on_token=on_token)
        t_fail = time.perf_counter()
    finally:
        stop_server(proc)
    rec = {"kind": "recover", "label": a.label, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "launch": a.launch,
           "spare": a.spare_url or a.spare_launch, "after_tokens": a.after_tokens, "kill_fired": "t" in fired,
           "kill_rc": fired.get("rc"), "first_completed": first["completed"], "first_error": first["error"],
           "committed_tokens": len(first["ids"]), "note": a.note}
    if first["completed"] or not first["ids"]:
        rec["outcome"] = "no failure to recover from" if first["completed"] else "nothing committed"
        text, rest = first["text"], None
    else:
        t0 = time.perf_counter()
        spare = None
        if a.spare_url:
            shost, sport = split_url(a.spare_url)
        else:
            shost, sport = host, port
            spare = launch_server(a.spare_launch, a.server_log)
        try:
            if not wait_health(shost, sport, a.health_wait):
                print("spare server did not become healthy", file=sys.stderr)
                return 2
            t_ready = time.perf_counter()
            remaining = a.n_predict - len(first["ids"])
            rest = stream_completion(shost, sport, [prompt] + first["ids"], remaining, timeout=a.timeout)
        finally:
            stop_server(spare)
        text = first["text"] + rest["text"]
        replay_s = (rest["ttft_ms"] or 0) / 1000.0
        rec.update(outcome="resumed" if rest["completed"] else "spare failed", spare_error=rest["error"],
                   tokens_after=rest["tokens"], detect_s=t_fail - fired["t"] if "t" in fired else None,
                   spare_ready_s=t_ready - t0, replay_first_token_s=replay_s,
                   mttr_s=(t_ready - t_fail) + replay_s, spare_decode_tps=rest["decode_tps"])
    rec["results"] = [{"text": text, "completed": rest is not None and rest["completed"] or first["completed"]}]
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{a.label}: {rec.get('outcome')}; committed {rec['committed_tokens']} tokens; "
          f"mttr={rec.get('mttr_s') and round(rec['mttr_s'], 2)}s (spare ready {rec.get('spare_ready_s') and round(rec['spare_ready_s'], 2)}s, "
          f"replay to first new token {rec.get('replay_first_token_s') and round(rec['replay_first_token_s'], 2)}s)")
    return 0


# ---------------------------------------------------------------- net

def send_bytes(host, port, mb):
    """Send `mb` megabytes to a `sink` on host:port and return the rate the sink measured."""
    buf = b"\0" * (1 << 20)
    deadline = time.time() + 15  # a sink started over SSH may not listen yet
    while True:
        try:
            s = socket.create_connection((host, port), timeout=60)
            break
        except ConnectionRefusedError:
            if time.time() > deadline:
                raise
            time.sleep(0.2)
    with s:
        for _ in range(mb):
            s.sendall(buf)
        s.shutdown(socket.SHUT_WR)
        with s.makefile() as f:
            reply = json.loads(f.readline())
    reply["mbps"] = reply["bytes"] * 8 / reply["seconds"] / 1e6 if reply.get("seconds") else None
    return reply


def cmd_sink(a):
    """Receive one stream of bytes and reply with the count and time: the far end of `net --tput-port`.

    Standard library only, so it runs on any worker with Python (iperf3 has no trusted Windows build).
    """
    srv = socket.create_server((a.host, a.port))
    srv.settimeout(a.timeout)
    conn, peer = srv.accept()
    conn.settimeout(a.timeout)
    total, t0 = 0, None
    while True:
        chunk = conn.recv(1 << 20)
        if not chunk:
            break
        if t0 is None:
            t0 = time.perf_counter()
        total += len(chunk)
    secs = time.perf_counter() - t0 if t0 else 0.0
    conn.sendall((json.dumps({"bytes": total, "seconds": secs}) + "\n").encode())
    conn.close()
    srv.close()
    print(json.dumps({"peer": peer[0], "bytes": total, "seconds": secs,
                      "mbps": total * 8 / secs / 1e6 if secs else None}))
    return 0


def cmd_net(a):
    out = {"host": a.host, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "label": a.label}
    count_flag = "-n" if platform.system() == "Windows" else "-c"
    try:
        p = subprocess.run(["ping", count_flag, str(a.count), a.host], capture_output=True, text=True, timeout=a.count * 3 + 30)
        rtts = [float(x) for x in re.findall(r"time[=<]([\d.]+)\s*ms", p.stdout)]
        out["ping"] = {"sent": a.count, "received": len(rtts), "p50_ms": pct(rtts, 50), "p95_ms": pct(rtts, 95),
                       "max_ms": max(rtts) if rtts else None}
    except Exception as exc:
        out["ping"] = {"error": str(exc)}
    if a.iperf:
        try:
            p = subprocess.run(["iperf3", "-c", a.host, "-t", "5", "-J"], capture_output=True, text=True, timeout=60)
            j = json.loads(p.stdout)
            out["iperf_mbps"] = j["end"]["sum_received"]["bits_per_second"] / 1e6
        except Exception as exc:
            out["iperf_mbps"] = f"error: {exc}"
    if a.tput_port:
        try:
            out["tput"] = send_bytes(a.host, a.tput_port, a.tput_mb)
        except Exception as exc:
            out["tput"] = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(dict(out, kind="net")) + "\n")
    return 0


# ---------------------------------------------------------------- compare and report

def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def first_texts(recs):
    for r in recs:
        if r.get("results"):
            return r["results"][0]["text"]
    return ""


def cmd_compare(a):
    ta, tb = first_texts(load(a.a)), first_texts(load(a.b))
    n = min(len(ta), len(tb))
    div = next((i for i in range(n) if ta[i] != tb[i]), None)
    if div is None and len(ta) == len(tb):
        print(f"identical: {len(ta)} characters")
        return 0
    where = div if div is not None else n
    print(f"differ at character {where} (lengths {len(ta)} and {len(tb)})")
    return 1


def cmd_report(a):
    rows = []
    for path in a.files:
        for r in load(path):
            if r.get("kind") in ("net", "killtest", "recover") or "results" not in r:
                continue
            r0 = r["results"][0]
            rows.append((r["label"], r["streams"], r0.get("ttft_ms"), r0.get("decode_tps"), r0.get("itl_p50_ms"),
                         r0.get("itl_p95_ms"), r.get("aggregate_tps"), r.get("proc_bytes_per_processed_token"),
                         all(x["completed"] for x in r["results"])))
    f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    print("| label | streams | ttft ms | decode tok/s | itl p50 ms | itl p95 ms | aggregate tok/s "
          "| server bytes/processed token | completed |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lab, s, t, d, p50, p95, ag, bpt, ok in rows:
        print(f"| {lab} | {s} | {f(t, 0)} | {f(d, 2)} | {f(p50)} | {f(p95)} | {f(ag, 2)} | {f(bpt, 0)} | {ok} |")
    return 0


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    n = sub.add_parser("net")
    n.add_argument("--host", required=True)
    n.add_argument("--count", type=int, default=200)
    n.add_argument("--iperf", action="store_true")
    n.add_argument("--tput-port", type=int, help="send to a `lanbench.py sink` on this port of --host")
    n.add_argument("--tput-mb", type=int, default=200, help="megabytes to send for --tput-port")
    n.add_argument("--label", default="")
    n.add_argument("--out")
    n.set_defaults(fn=cmd_net)

    s = sub.add_parser("sink", help="receive bytes for `net --tput-port` (runs on the far machine)")
    s.add_argument("--host", default="0.0.0.0", help="address to listen on; use the LAN address")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--timeout", type=int, default=120)
    s.set_defaults(fn=cmd_sink)

    b = sub.add_parser("bench")
    b.add_argument("--url", help="llama-server base URL, for example http://127.0.0.1:8080")
    b.add_argument("--launch", help="command that starts llama-server; stopped after the run")
    b.add_argument("--server-log", help="file that receives the launched server's output")
    b.add_argument("--port", type=int, default=8080, help="port of the launched server")
    b.add_argument("--server-bin", default="llama-server")
    b.add_argument("--label", required=True, help="what this run is, for example mbp+win-wired-27b")
    b.add_argument("--out", required=True, help="JSONL file to append to")
    b.add_argument("--prompt-tokens", type=int, default=2000)
    b.add_argument("--n-predict", type=int, default=128)
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--streams", default="1", help="comma list, for example 1,2,4")
    b.add_argument("--iface", help="network interface whose byte counters to read (this machine)")
    b.add_argument("--warmup", action="store_true")
    b.add_argument("--health-wait", type=int, default=300)
    b.add_argument("--note", default="")
    b.set_defaults(fn=cmd_bench)

    k = sub.add_parser("killtest")
    k.add_argument("--url", required=True)
    k.add_argument("--kill-cmd", required=True, help="shell command that stops a worker, run once after --after-tokens")
    k.add_argument("--after-tokens", type=int, default=32)
    k.add_argument("--n-predict", type=int, default=256)
    k.add_argument("--prompt-tokens", type=int, default=500)
    k.add_argument("--timeout", type=int, default=120)
    k.add_argument("--label", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--health-wait", type=int, default=300)
    k.set_defaults(fn=cmd_killtest)

    v = sub.add_parser("recover", help="kill a worker mid-answer, move to a spare, replay the committed tokens")
    v.add_argument("--url", required=True, help="primary server URL (also the restarted spare's, with --spare-launch)")
    v.add_argument("--launch", help="command that starts the primary server")
    v.add_argument("--spare-launch", help="command that starts a server on the spare worker after the failure")
    v.add_argument("--spare-url", help="a hot standby server already loaded on the spare worker")
    v.add_argument("--kill-cmd", required=True)
    v.add_argument("--after-tokens", type=int, default=32)
    v.add_argument("--n-predict", type=int, default=256)
    v.add_argument("--prompt-tokens", type=int, default=200)
    v.add_argument("--timeout", type=int, default=300)
    v.add_argument("--health-wait", type=int, default=600)
    v.add_argument("--server-log")
    v.add_argument("--label", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--note", default="")
    v.set_defaults(fn=cmd_recover)

    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=cmd_compare)

    r = sub.add_parser("report")
    r.add_argument("files", nargs="+")
    r.set_defaults(fn=cmd_report)

    a = ap.parse_args(argv)
    if a.cmd == "bench" and not (a.url or a.launch):
        ap.error("bench needs --url or --launch")
    if a.cmd == "recover" and not (a.spare_launch or a.spare_url):
        ap.error("recover needs --spare-launch or --spare-url")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

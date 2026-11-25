# lan: slicing a model across machines on a LAN

Harness for the experiment scoped in `plan/2026-11-25-lan-slicing-experiment.md`: split one model's layers across
machines with `llama.cpp` RPC and measure what the network costs. Standard library Python only.

## Install

TODO: nothing to install for the harness. It needs Python 3.9 or later and a `llama-server` to talk to.
The workers need the same `llama.cpp` commit on every machine:

```sh
./build-rpc.sh ~/llama.cpp-rpc          # macOS or Linux; BACKEND=metal|cuda|cpu, COMMIT=cd959bae9 by default
```

Windows: `build-rpc.ps1` (written, untested).

## Use

Start a worker on each other machine, on its LAN address (never the open internet; the RPC port has no security):

```sh
ggml-rpc-server --host 192.168.1.20 --port 50052   # the worker binary is `ggml-rpc-server` at commit cd959bae9
```

On the main machine, run the model split over them, then measure:

```sh
python3 lanbench.py net --host 192.168.1.20 --iperf --label wired --out results/net.jsonl
python3 lanbench.py bench --label mbp+win-wired-27b --out results/run.jsonl --streams 1,2,4 --iface en7 \
  --launch "llama-server -m MODEL.gguf -ngl 99 --rpc 192.168.1.20:50052 --tensor-split 60,40 --port 8080 --no-webui" \
  --url http://127.0.0.1:8080
python3 lanbench.py killtest --label kill-worker --out results/run.jsonl --url http://127.0.0.1:8080 \
  --kill-cmd "ssh chira@192.168.1.20 taskkill /F /IM ggml-rpc-server.exe" --after-tokens 32
python3 lanbench.py compare results/single.jsonl results/run.jsonl      # same greedy text?
python3 lanbench.py report results/run.jsonl                            # markdown table
```

`bench` records time to first token, decode tokens per second, inter-token latency p50 and p95, aggregate speed at each
stream count, and bytes per token on the chosen interface (this machine only). `killtest` records whether an answer
survives a killed worker. Decoding is greedy with a fixed seed, so a split run can be compared with a single-machine run.

## Test

```sh
python3 -I test_lanbench.py
```

Uses a fake server; no model, GPU or network needed.

## Rules for a real run

Fleet rules apply (`~/Code/fleet/RULES.md`): ask the quench session before using the MacBook Pro's GPU; no timing while
Photos media analysis or Time Machine runs; models load from the internal disk; register the run with
`delegate register lan-slice agent --eta N`; the Windows laptop's `EmergicOffice` service is paused only for an agreed
test window. Netcore's machines are not used (client installation).

## Not done

Nothing has been run against a real model or real workers. The Windows build script is untested. Per-hop software cost
(more stages as extra `ggml-rpc-server` processes on one machine) uses the same commands with more `--rpc` entries.

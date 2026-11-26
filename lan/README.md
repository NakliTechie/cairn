# lan: slicing a model across machines on a LAN

A harness that splits one model's layers across machines with `llama.cpp` RPC and measures what the network costs:
speed per token, bytes on the wire, many chats at once, and what happens when a machine leaves. Standard library
Python only.

## Install

The harness needs Python 3.9 or later and a `llama-server` to talk to. Every machine must run the same `llama.cpp`
build, because the RPC protocol has to match:

```sh
./build-rpc.sh ~/llama.cpp-rpc          # macOS or Linux; BACKEND=metal|cuda|cpu, COMMIT=cd959bae9 by default
```

On Windows, the official release zip at the same build number (for example `llama-b12110-bin-win-cpu-x64.zip` or
`...-win-vulkan-x64.zip`) already ships `ggml-rpc-server.exe`; it picks the CPU variant at run time, so it also runs on
CPUs without AVX-512. `build-rpc.ps1` builds from source instead (untested).

## Use

Start a worker on each other machine, on its LAN address (never the open internet; the RPC port has no security):

```sh
ggml-rpc-server --host 192.168.1.20 --port 50052 -c   # -c caches received weights, so the next load skips the upload
```

On the main machine, run the model split over the workers, then measure:

```sh
python3 lanbench.py sink --host 192.168.1.20 --port 50052                # on the worker, while no RPC worker runs
python3 lanbench.py net --host 192.168.1.20 --tput-port 50052 --out results/net.jsonl   # ping + throughput
python3 lanbench.py bench --label split-27b --out results/run.jsonl --streams 1,2,4 --server-log results/srv.log \
  --launch "llama-server -m MODEL.gguf -ngl 99 --rpc 192.168.1.20:50052 --tensor-split 20,80 --port 8080 --no-webui" \
  --url http://127.0.0.1:8080
python3 lanbench.py killtest --label kill-worker --out results/run.jsonl --url http://127.0.0.1:8080 \
  --kill-cmd "ssh USER@192.168.1.20 taskkill /F /IM ggml-rpc-server.exe" --after-tokens 32
python3 lanbench.py recover --label recover --out results/recover.jsonl --url http://127.0.0.1:8080 \
  --launch "llama-server -m MODEL.gguf -ngl 99 --rpc 192.168.1.20:50052 --port 8080" \
  --spare-url http://127.0.0.1:8081 --kill-cmd "..." --after-tokens 32
python3 lanbench.py compare results/single.jsonl results/run.jsonl      # same greedy text?
python3 lanbench.py report results/run.jsonl                            # markdown table
```

What each records:
- `bench`: time to first token, decode tokens per second, inter-token latency p50 and p95, aggregate speed at each
  stream count, and, for a server it launched on macOS, the server process's own bytes per processed token (from
  `nettop`, so other traffic on the machine is excluded). `--iface` adds whole-interface counters.
- `killtest`: whether an answer survives a killed worker.
- `recover`: kills a worker after N tokens, moves to a spare (`--spare-launch` restarts a server on a warm spare
  worker; `--spare-url` uses a hot standby that is already loaded), replays the prompt plus the token ids already
  received, and records the time to recover and the joined text.

Decoding is greedy with a fixed seed, so a split run can be compared with a single-machine run.

## Behaviour worth knowing

- When a worker drops, `llama.cpp` aborts the whole main server (`RPC_STATUS_ASSERT` in `ggml-rpc.cpp`), so every
  request in flight is lost. `recover` works around this from outside the server.
- In `--tensor-split`, RPC workers come before the local GPU in the device order (check `--list-devices` and the
  server log); the first device gets the first layers.
- On Windows, closing the SSH session that started a worker did not stop it in our runs; stop it by process name.
- Activations cross the network as 32-bit floats, and the attention mask travels with each token, so the bytes per
  token are several times hidden size × 2.

## Test

```sh
python3 -I test_lanbench.py
```

Uses a fake server; no model, GPU or network needed. Two tests assert timing bounds and can fail on a heavily
loaded machine.

## Fair measurements

Run one heavy job per machine at a time; time nothing while backups or media indexing run; load models from the
internal disk, not USB; keep the worker port on the LAN and firewall it to the main machine's address.

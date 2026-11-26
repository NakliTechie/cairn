"""Free, deterministic tests for lanbench.py: a fake llama-server streams tokens with known delays.

Run: python3 -I test_lanbench.py     (exit 0 passes). No model, no GPU, no network beyond 127.0.0.1.
"""
import http.server
import json
import os
import socketserver
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lanbench  # noqa: E402

FIRST_DELAY, TOKEN_DELAY, DROP_AFTER = 0.20, 0.02, {"n": None}


class Fake(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        n = req["n_predict"]
        # a replay prompt is [prompt string, id, id, ...]: continue after the replayed tokens, never drop
        start = len(req["prompt"]) - 1 if isinstance(req["prompt"], list) else 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(FIRST_DELAY)
        for i in range(start, start + n):
            if start == 0 and DROP_AFTER["n"] is not None and i >= DROP_AFTER["n"]:
                self.connection.close()  # the worker died: the stream just stops
                return
            last = i == start + n - 1
            obj = {"content": f"t{i} ", "tokens": [100 + i], "stop": last}
            if last:
                obj["timings"] = {"predicted_n": n}
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(TOKEN_DELAY)


class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = Srv(("127.0.0.1", 0), Fake)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        DROP_AFTER["n"] = None

    def test_pct(self):
        self.assertEqual(lanbench.pct([1, 2, 3, 4, 5], 50), 3)
        self.assertIsNone(lanbench.pct([], 50))
        self.assertAlmostEqual(lanbench.pct([0, 10], 95), 9.5)

    def test_prompt_is_deterministic_and_sized(self):
        a, b = lanbench.make_prompt(500), lanbench.make_prompt(500)
        self.assertEqual(a, b)
        self.assertGreater(len(a), 500 * 4)

    def test_stream_measures_ttft_and_rate(self):
        r = lanbench.stream_completion("127.0.0.1", self.port, "hi", 20)
        self.assertTrue(r["completed"])
        self.assertEqual(r["tokens"], 20)
        self.assertGreater(r["ttft_ms"], FIRST_DELAY * 1000 * 0.9)
        self.assertLess(r["ttft_ms"], FIRST_DELAY * 1000 * 3)
        # one token every ~20 ms is about 50 tokens/s; allow scheduler noise
        self.assertGreater(r["decode_tps"], 25)
        self.assertLess(r["decode_tps"], 55)
        self.assertEqual(r["server_timings"], {"predicted_n": 20})

    def test_dropped_stream_is_a_result_not_a_crash(self):
        DROP_AFTER["n"] = 5
        r = lanbench.stream_completion("127.0.0.1", self.port, "hi", 20)
        self.assertFalse(r["completed"])
        self.assertEqual(r["tokens"], 5)
        self.assertIn("closed", r["error"])

    def test_streams_run_together(self):
        results, wall = lanbench.run_streams("127.0.0.1", self.port, "hi", 20, 3)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r["completed"] for r in results))
        # three in parallel take about one stream's time, not three
        self.assertLess(wall, 1.5)

    def test_bench_writes_a_record_and_report_reads_it(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.jsonl")
            rc = lanbench.main(["bench", "--url", self.url, "--label", "fake", "--out", out, "--n-predict", "10",
                                "--prompt-tokens", "50", "--repeats", "2", "--streams", "1,2"])
            self.assertEqual(rc, 0)
            recs = [json.loads(l) for l in open(out)]
            self.assertEqual([(r["streams"], r["repeat"]) for r in recs], [(1, 0), (1, 1), (2, 0), (2, 1)])
            self.assertEqual(recs[2]["tokens_total"], 20)

    def test_compare_detects_divergence(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, c = (os.path.join(d, n) for n in ("a", "b", "c"))
            for path, text in ((a, "t0 t1 t2"), (b, "t0 t1 t2"), (c, "t0 t1 X")):
                open(path, "w").write(json.dumps({"results": [{"text": text}]}) + "\n")
            self.assertEqual(lanbench.main(["compare", a, b]), 0)
            self.assertEqual(lanbench.main(["compare", a, c]), 1)

    def test_killtest_runs_the_command_once_and_records_abort(self):
        DROP_AFTER["n"] = 12  # the fake dies by itself; the kill command is a harmless marker
        with tempfile.TemporaryDirectory() as d:
            out, marker = os.path.join(d, "k.jsonl"), os.path.join(d, "marker")
            rc = lanbench.main(["killtest", "--url", self.url, "--kill-cmd", f"echo x >> {marker}", "--after-tokens", "5",
                                "--n-predict", "30", "--prompt-tokens", "50", "--label", "fake", "--out", out])
            self.assertEqual(rc, 0)
            rec = json.loads(open(out).read())
            self.assertTrue(rec["kill_fired"])
            self.assertFalse(rec["completed"])
            self.assertEqual(rec["tokens_total"], 12)
            self.assertEqual(open(marker).read().count("x"), 1)

    def test_sink_and_send_measure_the_bytes_sent(self):
        import socket as _s
        with _s.socket() as probe:  # pick a free local port
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        t = threading.Thread(target=lanbench.main, args=(["sink", "--host", "127.0.0.1", "--port", str(port),
                                                          "--timeout", "20"],), daemon=True)
        t.start()
        rep = None
        for _ in range(100):  # retry until the sink listens; the first connection that succeeds is the send
            try:
                rep = lanbench.send_bytes("127.0.0.1", port, 8)
                break
            except ConnectionRefusedError:
                time.sleep(0.05)
        t.join(timeout=20)
        self.assertEqual(rep["bytes"], 8 << 20)
        self.assertGreater(rep["mbps"], 0)

    def test_recover_replays_committed_tokens_on_the_spare(self):
        DROP_AFTER["n"] = 12  # the primary's stream dies after 12 tokens
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.jsonl")
            rc = lanbench.main(["recover", "--url", self.url, "--spare-url", self.url, "--kill-cmd", "true",
                                "--after-tokens", "5", "--n-predict", "30", "--prompt-tokens", "20",
                                "--label", "fake", "--out", out, "--health-wait", "5"])
            self.assertEqual(rc, 0)
            rec = lanbench.load(out)[0]
            self.assertEqual(rec["outcome"], "resumed")
            self.assertEqual(rec["committed_tokens"], 12)
            self.assertEqual(rec["tokens_after"], 18)
            self.assertEqual(rec["results"][0]["text"], "".join(f"t{i} " for i in range(30)))
            self.assertGreater(rec["mttr_s"], 0)

    def test_proc_bytes_and_processed_tokens(self):
        v = lanbench.proc_bytes(os.getpid())
        self.assertTrue(v is None or (isinstance(v[0], int) and isinstance(v[1], int)))
        res = [{"server_timings": {"prompt_n": 10, "predicted_n": 5}}, {"server_timings": {"prompt_n": 3, "predicted_n": 2}}]
        self.assertEqual(lanbench.processed_tokens(res), 20)
        self.assertIsNone(lanbench.processed_tokens([{"server_timings": None}]))

    def test_iface_bytes_reads_a_real_interface_or_none(self):
        # loopback exists on macOS (lo0) and Linux (lo); either gives two integers or None, never an exception
        v = lanbench.iface_bytes("lo0" if sys.platform == "darwin" else "lo")
        self.assertTrue(v is None or (isinstance(v[0], int) and isinstance(v[1], int)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

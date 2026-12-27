"""A server that answers as a model would, with recorded algorithms, to try the system without a model.

    python tests/server.py 8000 recordings/520.json.gz

Of every four answers, one is an algorithm with an attribute that nobody sets, which Repair can fix, and one is not code."""

import gzip
import http.server
import json
import sys
import threading


def answers(path):
    """The recorded algorithms, each one as the text of an answer."""
    with gzip.open(path, "rt") as f:
        for x in json.load(f):
            parts = {i["part"]: i["code"] for i in x["items"] if i["kind"] == "component"}
            if parts:
                yield (
                    "# Description: a recorded algorithm\n```python\n" + "\n\n".join(parts.values()) + "\n```"
                )


def broken(answer):
    return answer.replace("def run(s):\n", "def run(s):\n    s.rate = s.speed * 2\n", 1)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        with self.server.lock:
            k = self.server.given
            self.server.given += 1
        text = self.server.texts[k % len(self.server.texts)]
        text = (
            "The sea is wide and the function has no minimum."
            if k % 4 == 2
            else broken(text)
            if k % 4 == 1
            else text
        )
        body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def serve(port, path):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.texts, server.given, server.lock = list(answers(path)), 0, threading.Lock()
    return server


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2]).serve_forever()

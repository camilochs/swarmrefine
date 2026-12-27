"""A server that answers as a model would, with recorded algorithms, to try the system without a model.

    python tests/server.py 8000 recordings/520.json.gz

It takes some seconds for each answer, as a model does, because a repair may last as long as the answer took. Of every four
answers, one is an algorithm with an attribute that nobody sets, which Repair can fix, and one is not code. The third request
fails, as when a server is busy."""

import gzip
import http.server
import json
import sys
import threading
import time


def recorded(path):
    """The recorded answers whose algorithm runs, the quickest algorithms first."""
    with gzip.open(path, "rt") as f:
        return sorted((x for x in json.load(f)["answers"] if x["items"]), key=lambda x: x["tests"][0]["sec"])


def text(x):
    components = [i["code"] for i in x["items"] if i["kind"] == "component"]
    return "# Description: a recorded algorithm\n```python\n" + "\n\n".join(components) + "\n```"


def broken(answer):
    return answer.replace("def run(s):\n", "def run(s):\n    s.rate = s.speed * 2\n", 1)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        time.sleep(self.server.seconds)
        with self.server.lock:
            self.server.asked += 1
            if self.server.asked == 3:
                self.send_error(503)
                return
            k = self.server.given
            self.server.given += 1
        answer = self.server.texts[k % len(self.server.texts)]
        if k % 4 == 1:
            answer = broken(answer)
        if k % 4 == 2:
            answer = "The sea is wide and the function has no minimum."
        body = json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def serve(port, path, seconds=20):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.texts = [text(x) for x in recorded(path)]
    server.seconds, server.asked, server.given, server.lock = seconds, 0, 0, threading.Lock()
    return server


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2]).serve_forever()

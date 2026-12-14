"""Deterministic stand-in for a chat-completions server, for tests. No network beyond localhost."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAKE_QUOTE = "This sentence was invented and appears nowhere in the source text at all."


def _data(text):
    m = re.search(r"<<<DATA\n(.*?)\nDATA>>>", text, re.S)
    return m.group(1) if m else ""


def answer(prompt):
    task = (re.search(r"\[\[task:(\w+)\]\]", prompt) or [None, ""])[1]
    if task == "extract":
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", _data(prompt)) if len(s.strip()) >= 30]
        claims = [{"claim": "Finding: " + s[:80], "quote": s, "location": "body", "confidence": "medium"}
                  for s in sents[:2]]
        claims.append({"claim": "An invented finding", "quote": FAKE_QUOTE, "location": "none", "confidence": "low"})
        return {"claims": claims}
    if task == "queries":
        return {"queries": ["pause timing reading", "rhythm naming speed"]}
    if task == "propose":
        seen = {}
        for cid, paper in re.findall(r"\[(P?C-\d+)\] paper (P-[0-9a-f]+)", prompt):
            seen.setdefault(paper, cid)
        protected = any(c.startswith("PC-") for c in seen.values())
        connects = list(seen.values())[:2]
        if protected:
            stmt = ("Children in the slower listening group show a larger benefit from response onset delay "
                    "than children in the faster group.")
            measure = "Difference in R2 gain between the two listening groups."
        else:
            stmt = ("Average pause length between words in the naming task adds explained variance in end of "
                    "year reading beyond the screening scores.")
            measure = "Gain in cross-validated R2 over the screening-score model."
        return {"statement": stmt, "mechanism": "Pauses index retrieval speed, which supports decoding.",
                "prediction": "A positive gain of about two points of R2.",
                "measure": measure,
                "threshold": "Gain of at least 0.01 above the shuffled-feature noise floor.",
                "kill_rule": "Gain below the noise floor in grouped cross-validation.",
                "probability": 0.35, "cost": "low, one feature from existing timing tables",
                "parents": [], "connects": connects}
    if task == "critique":
        return {"objections": ["Pause length may simply track age; add age to the base model."],
                "verdict": "revise", "revised": {"probability": 0.3, "mechanism": "ignored"}}
    if task == "interpret":
        return {"lesson": "Pause length carried little signal beyond the screening scores.",
                "failure_class": "no_signal", "do_not_repeat_unless": "a cleaner pause detector is available",
                "probability_after": 0.15}
    if task == "reflect":
        return {"lines": [{"id": "L-01", "status": "parked", "reason": "try parking early"},
                          {"id": None, "title": "Response onset", "question": "Does response onset delay help?",
                           "queries": ["response onset delay children"], "status": "active", "priority": 5,
                           "exploration": False, "reason": "new angle"}],
                "playbook_notes": ["Report the noise floor with every gain."]}
    return {"error": "unknown task"}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.server.requests.append({"body": body, "auth": self.headers.get("Authorization")})
        prompt = next((m["content"] for m in body["messages"] if m["role"] == "user"), "")
        content = "<think>working it out</think>\n```json\n" + json.dumps(answer(prompt)) + "\n```"
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": content,
                                                   "reasoning_content": "fake reasoning"}}],
                          "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": 50}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class QuickServer(ThreadingHTTPServer):
    def server_bind(self):
        """Plain bind: HTTPServer would look up the host name here, which can take many seconds on some machines."""
        import socketserver
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def start():
    """Start on a free port in a daemon thread; returns (server, base_url)."""
    srv = QuickServer(("127.0.0.1", 0), Handler)
    srv.requests = []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"

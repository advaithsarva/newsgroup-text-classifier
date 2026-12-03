"""ZERO workbench for newsgroup-text-classifier.

Stdlib HTTP server. Calls the project's real clean/tfidf/kmeans/lda modules on
the offline 6-document fixture from tests/test_pipeline.py (badged SAMPLE).
No 20 Newsgroups download, no API key, no third-party web framework.

    python ui.py --port 8000 --no-browser
"""

import argparse
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
sys.path.insert(0, SRC)

import clean as text_clean  # noqa: E402  (src is added to sys.path above)
import kmeans as cluster_mod  # noqa: E402
import lda as topic_mod  # noqa: E402
import tfidf as vector_mod  # noqa: E402

UI_DIR = os.path.join(HERE, "ui")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/zero.css": ("zero.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    # Fixed whitelist entry: the restyled, self-contained plot at the repo root.
    "/clusters.html": ("../clusters.html", "text/html; charset=utf-8"),
}

# The exact fixture used by tests/test_pipeline.py: three topics, two documents
# each. All calls on these are SAMPLE data, never the held-out 20 Newsgroups run.
SAMPLE_DOCS = [
    "NASA launched the Space Shuttle in 1969. Contact nasa@example.com.",
    "The graphics card renders 2 million polygons, see http://example.com/gpu",
    "My committee discussed the budget at length <b>yesterday</b>.",
    "Orbital mechanics and rocket propulsion are space flight topics.",
    "This video graphics card driver keeps crashing on boot.",
    "The committee vote on the budget was postponed again.",
]
SAMPLE_TRUTH = [0, 1, 2, 0, 1, 2]
SAMPLE_NAMES = ["space", "graphics", "committee"]

_cache = None


def _num(x):
    v = float(x)
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def overview():
    """Measured figures from README.md plus the SAMPLE fixture description."""
    return {
        "project": "newsgroup-text-classifier",
        "reference": [
            {"task": "Classification · 20 categories", "accuracy": 0.706, "f1": 0.694},
            {"task": "Classification · 4 categories", "accuracy": 0.843, "f1": 0.840},
            {"task": "KMeans · 20 categories", "ari": 0.112, "nmi": 0.377},
            {"task": "KMeans · 4 categories", "ari": 0.330, "nmi": 0.455},
        ],
        "reference_source": "README.md · official by-date split, headers/footers/quotes removed",
        "sample": {
            "documents": len(SAMPLE_DOCS),
            "categories": len(SAMPLE_NAMES),
            "source": "tests/test_pipeline.py fixture",
        },
        "artifact": "clusters.html · interactive 20-cluster scatter from a prior --plot run",
    }


def run_sample():
    """Real stages, real sklearn, on the SAMPLE corpus. Cached after first call."""
    global _cache
    if _cache is not None:
        return _cache

    docs = text_clean.clean_corpus(SAMPLE_DOCS)
    assert len(docs) == len(SAMPLE_TRUTH), "cleaning changed the corpus length"
    matrix, vec = vector_mod.vectorize(docs, min_df=1)
    predicted, model = cluster_mod.cluster(matrix, k=3)
    scores = cluster_mod.score(SAMPLE_TRUTH, predicted)
    labels = cluster_mod.label_clusters(SAMPLE_TRUTH, predicted, SAMPLE_NAMES)
    terms = cluster_mod.top_terms(model, vec, n=6)

    cmatrix, cvec = topic_mod.counts(docs, min_df=1)
    topic_model = topic_mod.topics(cmatrix, 3)
    topic_labels = cluster_mod.label_clusters(SAMPLE_TRUTH, topic_model.transform(cmatrix).argmax(axis=1), SAMPLE_NAMES)
    topic_terms = cluster_mod.top_terms(topic_model, cvec, n=6)

    _cache = {
        "corpus": len(docs),
        "features": int(matrix.shape[1]),
        "clusters": [
            {"id": int(i), "label": labels[i], "terms": list(terms[i])}
            for i in range(len(labels))
        ],
        "topics": [
            {"id": int(i), "label": topic_labels[i], "terms": list(topic_terms[i])}
            for i in range(len(topic_labels))
        ],
        "ari": _num(scores["ari"]),
        "nmi": _num(scores["nmi"]),
        "assignments": [int(v) for v in predicted],
    }
    return _cache


def check_guard(payload):
    """k > documents must raise, never clamp (CLAUDE.md hard rule 4)."""
    docs = text_clean.clean_corpus(SAMPLE_DOCS)
    matrix, _ = vector_mod.vectorize(docs, min_df=1)
    k = payload.get("k", 9)
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError("k must be an integer")
    try:
        cluster_mod.cluster(matrix, k)
    except ValueError as exc:
        return {"k": k, "raised": True, "error": str(exc)}
    return {"k": k, "raised": False, "error": None}


class Handler(BaseHTTPRequestHandler):
    server_version = "ZERO-UI/1.0"

    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name, ctype):
        path = os.path.join(UI_DIR, name)
        if not os.path.isfile(path):
            self._json(404, {"error": "missing static file"})
            return
        with open(path, "rb") as fh:
            body = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length <= 0 or length > 1_000_000:
            raise ValueError("empty or oversized request body")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def do_GET(self):
        path = urlparse(self.path).path
        if path in STATIC:
            name, ctype = STATIC[path]
            self._static(name, ctype)
        elif path == "/api/overview":
            self._json(200, overview())
        elif path == "/api/health":
            self._json(200, {"ok": True, "project": "newsgroup-text-classifier"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            payload = self._body()
            if path == "/api/run":
                self._json(200, run_sample())
            elif path == "/api/guard":
                self._json(200, check_guard(payload))
            elif path == "/api/clean":
                text = payload.get("text", "")
                if not isinstance(text, str) or len(text) > 10000:
                    raise ValueError("text must be a string of at most 10000 characters")
                self._json(200, {"cleaned": text_clean.clean(text)})
            else:
                self._json(404, {"error": "not found"})
        except (ValueError, KeyError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main():
    p = argparse.ArgumentParser(description="ZERO workbench: 20 Newsgroups pipeline")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = p.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = "http://%s:%d/" % (args.host, args.port)
    print("ZERO workbench at %s (Ctrl+C to stop)" % url, flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

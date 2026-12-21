"""
Minimal local Elasticsearch stand-in for pipeline tests (real elasticsearch-py client talks to it).

    python tests/local/fake_es_server.py --port 9299 --db D:/tmp/fake_es.sqlite
    $env:ES_URL = "http://127.0.0.1:9299"; $env:ES_API_KEY = ""

Implements: ping, index exists/create/delete/refresh/stats, _count, _mget, _bulk (index/create).
Each doc is checked against the index mapping: dense_vector dims, integer/long/float/boolean
types and nested shape cause a per-doc 400, like real ES. Unmapped fields are accepted
(dynamic mapping) but recorded in the `unmapped` table. Everything persists to SQLite.
"""

import argparse
import json
import os
import re
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse, unquote

LOCK = threading.Lock()
DB: sqlite3.Connection = None  # type: ignore


def init_db(path):
    global DB
    DB = sqlite3.connect(path, check_same_thread=False)
    DB.executescript(
        """
        CREATE TABLE IF NOT EXISTS indices(name TEXT PRIMARY KEY, body TEXT);
        CREATE TABLE IF NOT EXISTS docs(idx TEXT, id TEXT, source TEXT, PRIMARY KEY(idx, id));
        CREATE TABLE IF NOT EXISTS unmapped(idx TEXT, field TEXT, n INTEGER, PRIMARY KEY(idx, field));
        CREATE TABLE IF NOT EXISTS rejects(idx TEXT, id TEXT, reason TEXT);
        CREATE TABLE IF NOT EXISTS requests(method TEXT, path TEXT, status INTEGER);
        """
    )
    DB.commit()


def get_mapping(idx):
    row = DB.execute("SELECT body FROM indices WHERE name=?", (idx,)).fetchone()
    if not row:
        return None
    return (json.loads(row[0]).get("mappings") or {}).get("properties", {})


def _check(value, spec, path, unmapped, errors):
    t = spec.get("type", "object")
    if value is None:
        return
    if t == "dense_vector":
        dims = spec.get("dims")
        if not isinstance(value, list) or not all(isinstance(x, (int, float)) for x in value):
            errors.append(f"[{path}] dense_vector must be a list of numbers")
        elif dims and len(value) != dims:
            errors.append(f"[{path}] dense_vector has {len(value)} dims, mapping says {dims}")
        return
    vals = value if isinstance(value, list) else [value]
    for v in vals:
        if t in ("integer", "long", "short", "byte"):
            try:
                if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
                    raise ValueError
                int(v)
            except (ValueError, TypeError):
                errors.append(f"[{path}] failed to parse {v!r} as {t}")
        elif t in ("float", "double", "half_float", "scaled_float"):
            try:
                float(v)
            except (ValueError, TypeError):
                errors.append(f"[{path}] failed to parse {v!r} as {t}")
        elif t == "boolean":
            if not (isinstance(v, bool) or v in ("true", "false", "")):
                errors.append(f"[{path}] failed to parse {v!r} as boolean")
        elif t in ("nested", "object"):
            if not isinstance(v, dict):
                errors.append(f"[{path}] {t} field got {type(v).__name__}, expected object")
                continue
            _walk(v, spec.get("properties", {}), path + ".", unmapped, errors)
        elif t in ("keyword", "text"):
            if isinstance(v, (dict, list)):
                errors.append(f"[{path}] {t} field got {type(v).__name__}")


def _walk(doc, props, prefix, unmapped, errors):
    for k, v in doc.items():
        if k in props:
            _check(v, props[k], prefix + k, unmapped, errors)
        else:
            unmapped.add(prefix + k)


def validate(idx, src):
    props = get_mapping(idx)
    if props is None:
        return ["index_not_found_exception (auto-create disabled in fake)"], set()
    unmapped, errors = set(), []
    _walk(src, props, "", unmapped, errors)
    return errors, unmapped


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, status, body=None, head=False):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("X-Elastic-Product", "Elasticsearch")
        self.send_header("Content-Type", "application/vnd.elasticsearch+json;compatible-with=9")
        self.send_header("Content-Length", "0" if head else str(len(data)))
        self.end_headers()
        if not head and data:
            self.wfile.write(data)
        with LOCK:
            DB.execute("INSERT INTO requests VALUES(?,?,?)", (self.command, self.path, status))
            DB.commit()

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _route(self):
        u = urlparse(self.path)
        parts = [unquote(p) for p in u.path.strip("/").split("/") if p]
        return parts, {k: v[-1] for k, v in parse_qs(u.query).items()}

    def _err(self, status, typ, reason):
        self._send(status, {"error": {"type": typ, "reason": reason}, "status": status})

    # ---- verbs -------------------------------------------------------------
    def do_HEAD(self):
        parts, _ = self._route()
        if not parts:
            return self._send(200, head=True)
        with LOCK:
            ok = DB.execute("SELECT 1 FROM indices WHERE name=?", (parts[0],)).fetchone()
        self._send(200 if ok else 404, head=True)

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_PUT(self):
        self._dispatch("PUT")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method):
        parts, q = self._route()
        body = self._body()
        try:
            if not parts:
                return self._send(200, {"version": {"number": "9.0.0"}, "tagline": "You Know, for Search"})
            if parts == ["_bulk"] or (len(parts) == 2 and parts[1] == "_bulk"):
                return self._bulk(body, parts[0] if len(parts) == 2 else None, q)
            idx = parts[0]
            rest = parts[1:]
            if method == "PUT" and not rest:
                return self._create(idx, body)
            if method == "DELETE" and not rest:
                with LOCK:
                    n = DB.execute("DELETE FROM indices WHERE name=?", (idx,)).rowcount
                    DB.execute("DELETE FROM docs WHERE idx=?", (idx,))
                    DB.commit()
                return self._send(200, {"acknowledged": True}) if n else self._err(404, "index_not_found_exception", idx)
            if not self._exists(idx):
                return self._err(404, "index_not_found_exception", f"no such index [{idx}]")
            if rest == ["_refresh"]:
                return self._send(200, {"_shards": {"total": 1, "successful": 1, "failed": 0}})
            if rest == ["_count"]:
                with LOCK:
                    n = DB.execute("SELECT COUNT(*) FROM docs WHERE idx=?", (idx,)).fetchone()[0]
                return self._send(200, {"count": n, "_shards": {"total": 1, "successful": 1}})
            if rest and rest[0] == "_stats":
                with LOCK:
                    n, size = DB.execute(
                        "SELECT COUNT(*), COALESCE(SUM(LENGTH(source)),0) FROM docs WHERE idx=?", (idx,)
                    ).fetchone()
                s = {"docs": {"count": n}, "store": {"size_in_bytes": size}}
                return self._send(200, {"_all": {"primaries": s, "total": s},
                                        "indices": {idx: {"primaries": s, "total": s}}})
            if rest == ["_mget"]:
                ids = json.loads(body or b"{}").get("ids", [])
                with LOCK:
                    found = {r[0] for r in DB.execute(
                        f"SELECT id FROM docs WHERE idx=? AND id IN ({','.join('?' * len(ids))})",
                        (idx, *ids)).fetchall()} if ids else set()
                return self._send(200, {"docs": [{"_index": idx, "_id": i, "found": i in found} for i in ids]})
            if len(rest) == 2 and rest[0] == "_doc" and method == "GET":
                with LOCK:
                    r = DB.execute("SELECT source FROM docs WHERE idx=? AND id=?", (idx, rest[1])).fetchone()
                if not r:
                    return self._send(404, {"_index": idx, "_id": rest[1], "found": False})
                return self._send(200, {"_index": idx, "_id": rest[1], "found": True, "_source": json.loads(r[0])})
            return self._err(400, "fake_es_unsupported", f"{method} {self.path} not implemented in fake ES")
        except Exception as e:  # surface server bugs as 500s instead of hanging the client
            return self._err(500, "fake_es_exception", repr(e))

    def _exists(self, idx):
        with LOCK:
            return DB.execute("SELECT 1 FROM indices WHERE name=?", (idx,)).fetchone() is not None

    def _create(self, idx, body):
        if self._exists(idx):
            return self._err(400, "resource_already_exists_exception", f"index [{idx}] already exists")
        b = json.loads(body or b"{}")
        if "mappings" not in b and "settings" not in b and b:
            return self._err(400, "parse_exception", "unknown key in index body")
        with LOCK:
            DB.execute("INSERT INTO indices VALUES(?,?)", (idx, json.dumps(b)))
            DB.commit()
        self._send(200, {"acknowledged": True, "shards_acknowledged": True, "index": idx})

    def _bulk(self, body, default_idx, q):
        lines = [l for l in body.decode("utf-8").split("\n") if l.strip()]
        items, errors_any, i = [], False, 0
        while i < len(lines):
            action = json.loads(lines[i])
            op, meta = next(iter(action.items()))
            idx = meta.get("_index", default_idx)
            _id = meta.get("_id")
            if op == "delete":
                with LOCK:
                    DB.execute("DELETE FROM docs WHERE idx=? AND id=?", (idx, _id))
                items.append({op: {"_index": idx, "_id": _id, "status": 200, "result": "deleted"}})
                i += 1
                continue
            src = json.loads(lines[i + 1])
            i += 2
            errs, unmapped = validate(idx, src)
            # FAKE_ES_REJECT=<substring>: force a permanent per-doc 400 for any
            # doc id containing it, to exercise the caller's failed-id handling.
            reject_pat = os.getenv("FAKE_ES_REJECT")
            if reject_pat and _id and reject_pat in str(_id):
                errs.append(f"forced reject (FAKE_ES_REJECT={reject_pat})")
            if _id is None:
                errs.append("fake ES requires explicit _id")
            if errs:
                errors_any = True
                with LOCK:
                    DB.execute("INSERT INTO rejects VALUES(?,?,?)", (idx, str(_id), "; ".join(errs)))
                items.append({op: {"_index": idx, "_id": _id, "status": 400,
                                   "error": {"type": "document_parsing_exception", "reason": "; ".join(errs)}}})
                continue
            with LOCK:
                exists = DB.execute("SELECT 1 FROM docs WHERE idx=? AND id=?", (idx, _id)).fetchone()
                if op == "create" and exists:
                    errors_any = True
                    items.append({op: {"_index": idx, "_id": _id, "status": 409,
                                       "error": {"type": "version_conflict_engine_exception", "reason": "exists"}}})
                    continue
                DB.execute("INSERT OR REPLACE INTO docs VALUES(?,?,?)", (idx, _id, json.dumps(src)))
                for f in unmapped:
                    DB.execute("INSERT INTO unmapped VALUES(?,?,1) ON CONFLICT(idx,field) DO UPDATE SET n=n+1",
                               (idx, f))
            items.append({op: {"_index": idx, "_id": _id, "status": 200 if exists else 201,
                               "result": "updated" if exists else "created"}})
        with LOCK:
            DB.commit()
        self._send(200, {"took": 1, "errors": errors_any, "items": items})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9299)
    ap.add_argument("--db", required=True)
    a = ap.parse_args()
    init_db(a.db)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"fake ES on http://127.0.0.1:{a.port}  db={a.db}", flush=True)
    srv.serve_forever()

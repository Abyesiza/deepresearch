import hashlib
import ipaddress
import json
import re
import socket
import time
import urllib.request as ur
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

import pymupdf
import trafilatura
from trafilatura.utils import decode_file

from .core import Doc
from .net import UA, has_proxy, open_url

BLOCKED = {"pinterest.com", "tiktok.com", "instagram.com", "facebook.com"}
INTERNAL_SUFFIXES = (".local", ".localdomain", ".internal", ".intranet", ".corp", ".lan", ".home", ".arpa")
PUBMED = re.compile(r"^https?://pubmed\.ncbi\.nlm\.nih\.gov/(\d+)/?$")


def via(hit):
    return hit.arm.split(":")[0] if hit.arm else ""


class Guard(ur.HTTPRedirectHandler):
    def __init__(self, ok):
        self.ok = ok

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self.ok(newurl):
            raise ur.HTTPError(newurl, code, "blocked redirect", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Reader:
    def __init__(self, cache=".cache", timeout=12, max_chars=8000, max_bytes=15_000_000, delay=1.0, min_chars=200, blocked=BLOCKED, min_post_chars=80):
        self.dir = Path(cache)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.timeout, self.max_chars, self.max_bytes, self.delay, self.min_chars, self.blocked = timeout, max_chars, max_bytes, delay, min_chars, blocked
        self.min_post_chars = min_post_chars
        self.lock, self.last = Lock(), {}
        self.guard = lambda: Guard(self.safe)

    def safe(self, url):
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return False
        d = p.hostname.lower().removeprefix("www.")
        if any(d == b or d.endswith("." + b) for b in self.blocked):
            return False
        try:
            ipaddress.ip_address(d)
            literal = True
        except ValueError:
            literal = False
        try:
            return all(ipaddress.ip_address(i[4][0]).is_global for i in socket.getaddrinfo(p.hostname, None))
        except Exception:
            # Proxy-only networks can't resolve public hosts locally; the proxy will. Still refuse
            # anything that looks internal so the proxy can't be used to reach intranet hosts.
            return has_proxy() and not literal and "." in d and not d.endswith(INTERNAL_SUFFIXES)

    def pace(self, domain):
        with self.lock:
            wait = self.last.get(domain, 0) + self.delay - time.time()
            self.last[domain] = time.time() + max(0, wait)
        if wait > 0:
            time.sleep(wait)

    def parse(self, raw, ctype):
        if raw[:5] == b"%PDF-" or "pdf" in ctype:
            doc = pymupdf.open(stream=raw, filetype="pdf")
            text = "\n\n".join(doc.load_page(i).get_text("text").strip() for i in range(min(len(doc), 15)))
            doc.close()
            return "pdf", text, ()
        if ctype.startswith("text/plain"):
            return "text", raw.decode("utf-8", "ignore"), ()
        html = decode_file(raw)
        text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_precision=True) or ""
        return "html", text, tuple(dict.fromkeys(re.findall(r"href=[\"'](https?://[^\"'#\s]+)", html)))[:50]

    @staticmethod
    def fetch_url(url):
        """Map pages that serve bot challenges to their official machine-readable endpoint."""
        m = PUBMED.match(url)
        if m:
            return f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={m.group(1)}&rettype=abstract&retmode=text"
        return url

    def load(self, hit):
        src = self.fetch_url(hit.url)
        if not self.safe(hit.url) or not self.safe(src):
            return None
        domain = urlparse(hit.url).hostname.lower().removeprefix("www.")
        self.pace(domain)
        try:
            with open_url(src, self.timeout, handlers=(self.guard,), headers=UA) as r:
                ctype = (r.headers.get("Content-Type") or "").lower()
                kind, text, links = self.parse(r.read(self.max_bytes), ctype)
        except Exception:
            return None
        text = text.strip()
        return Doc(hit.url, domain, kind, text[: self.max_chars], hit.lang, hit.region, links, via(hit)) if len(text) >= self.min_chars else None

    def read(self, hit):
        if hit.text:
            text = hit.text.strip()
            domain = hit.domain or urlparse(hit.url).hostname.lower().removeprefix("www.")
            return Doc(hit.url, domain, hit.kind or "text", text[: self.max_chars], hit.lang, hit.region, (), via(hit)) if len(text) >= self.min_post_chars else None
        f = self.dir / (hashlib.sha1(hit.url.encode()).hexdigest() + ".json")
        if f.exists():
            d = json.loads(f.read_text())
            return Doc(**{**d, "links": tuple(d["links"]), "via": via(hit) or d.get("via", "")})
        doc = self.load(hit)
        if doc:
            f.write_text(json.dumps(asdict(doc)))
        return doc

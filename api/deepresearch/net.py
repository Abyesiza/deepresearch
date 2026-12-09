"""Resilient HTTP for corporate / mixed networks.

* Verifies TLS with the OS trust store (truststore), so TLS-inspecting proxies such as
  Zscaler work under Python 3.13's strict X.509 checks.
* Tries both routes - direct and via HTTP(S)_PROXY - and remembers per host which one
  worked, because on split networks some hosts only resolve directly and others only
  through the proxy.
"""
import threading
import urllib.request as ur
from urllib.parse import urlparse

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover - optional, falls back to certifi/OpenSSL defaults
    pass

UA = {"User-Agent": "Mozilla/5.0 (compatible; DeepResearchBot/1.0)"}
# Only for HTML search endpoints that reject bot agents; APIs like Wikimedia require an honest bot UA.
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

_lock = threading.Lock()
_route = {}


def has_proxy():
    return bool(ur.getproxies())


def _openers(handlers):
    # `handlers` are factories: urllib binds each handler instance to a single opener.
    direct = ur.build_opener(ur.ProxyHandler({}), *(h() for h in handlers))
    return [("direct", direct), ("proxy", ur.build_opener(*(h() for h in handlers)))] if has_proxy() else [("direct", direct)]


def open_url(url, timeout=12, handlers=(), headers=None):
    """Return an open response, trying the last-known-good route for the host first."""
    host = urlparse(url).hostname or ""
    routes = _openers(handlers)
    with _lock:
        pref = _route.get(host)
    routes.sort(key=lambda r: r[0] != pref)
    err = None
    for name, op in routes:
        try:
            r = op.open(ur.Request(url, headers=headers or UA), timeout=timeout)
            with _lock:
                _route[host] = name
            return r
        except ur.HTTPError:
            raise
        except Exception as e:
            err = e
    raise err


def get(url, timeout=12, headers=None):
    with open_url(url, timeout, headers=headers) as r:
        return r.read()

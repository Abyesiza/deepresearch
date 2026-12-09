import html
import json
import re
import threading
import time
import urllib.parse as up
import xml.etree.ElementTree as ET

from .core import Hit
from .net import BROWSER_UA, UA, get

REGIONS = {"en": "us-en", "fr": "fr-fr", "de": "de-de", "es": "es-es", "pt": "br-pt", "ar": "xa-ar", "zh": "cn-zh", "ja": "jp-jp", "ru": "ru-ru", "it": "it-it", "tr": "tr-tr", "ko": "kr-kr", "nl": "nl-nl", "pl": "pl-pl", "id": "id-en", "hi": "in-en"}

__all__ = ["UA", "BROWSER_UA", "REGIONS", "Source", "DDGSource", "WikiSource", "PubMedSource", "ArxivSource"]


def shorten(query, keep=4):
    """Keyword fallback for engines that AND every term (Wikipedia, PubMed, arXiv)."""
    words = [w for w in re.findall(r"[\w\-]+", query) if len(w) > 3 or w.isupper() or any(c.isdigit() for c in w)]
    return " ".join(words[:keep])


class Source:
    name = "source"
    langs = None
    shorten = True

    def search(self, query, lang, region, n):
        raise NotImplementedError

    def hits(self, query, lang, region, n):
        try:
            found = self.search(query, lang, region, n)
            short = shorten(query) if self.shorten else ""
            if not found and short and short != query:
                found = self.search(short, lang, region, n)
            return [Hit(u, t, lang, region, f"{self.name}:{lang}:{region}") for u, t in found]
        except Exception:
            return []


class DDGSource(Source):
    """DuckDuckGo HTML endpoint, scraped directly (works through TLS-inspecting proxies)."""

    name = "ddg"
    shorten = False
    gap = 1.0
    _lock = threading.Lock()
    _last = 0.0

    def _query(self, q, region, n):
        with DDGSource._lock:
            wait = DDGSource._last + self.gap - time.time()
            if wait > 0:
                time.sleep(wait)
            DDGSource._last = time.time()
        page = get("https://html.duckduckgo.com/html/?" + up.urlencode({"q": q, "kl": region}), timeout=8, headers=BROWSER_UA).decode("utf-8", "ignore")
        out = []
        for href, title in re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S):
            href = html.unescape(href)
            u = up.parse_qs(up.urlparse(href).query).get("uddg", [href])[0]
            if u.startswith("http") and "duckduckgo.com/y.js" not in u:
                out.append((u, html.unescape(re.sub(r"<[^>]+>", "", title)).strip()))
        return out[:n]

    def search(self, query, lang, region, n):
        res = self._query(query, region, n)
        return res + self._query(f"{query} filetype:pdf", region, max(2, n // 2)) if res else res


class WikiSource(Source):
    name = "wiki"

    def search(self, query, lang, region, n):
        u = f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit={n}&srsearch={up.quote(query)}"
        return [(f"https://{lang}.wikipedia.org/wiki/{up.quote(r['title'].replace(' ', '_'))}", r["title"]) for r in json.loads(get(u))["query"]["search"]]


class PubMedSource(Source):
    name = "pubmed"
    langs = ("en",)

    def search(self, query, lang, region, n):
        u = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&sort=relevance&retmax={n}&term={up.quote(query)}"
        return [(f"https://pubmed.ncbi.nlm.nih.gov/{i}/", "") for i in json.loads(get(u))["esearchresult"]["idlist"]]


class ArxivSource(Source):
    name = "arxiv"
    langs = ("en",)

    def search(self, query, lang, region, n):
        root = ET.fromstring(get(f"https://export.arxiv.org/api/query?max_results={n}&search_query=all:{up.quote(query)}"))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        return [(e.find("a:id", ns).text.replace("/abs/", "/pdf/").replace("http://", "https://"), e.find("a:title", ns).text) for e in root.findall("a:entry", ns)]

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

__all__ = ["UA", "BROWSER_UA", "REGIONS", "Source", "RichSource", "DDGSource", "WikiSource", "PubMedSource", "ArxivSource", "HackerNewsSource", "StackExchangeSource", "GDELTSource", "OpenAlexSource"]


def shorten(query, keep=4):
    """Keyword fallback for engines that AND every term (Wikipedia, PubMed, arXiv)."""
    words = [w for w in re.findall(r"[\w\-]+", query) if len(w) > 3 or w.isupper() or any(c.isdigit() for c in w)]
    return " ".join(words[:keep])


class Source:
    name = "source"
    langs = None
    shorten = True
    # After this many calls without a single result the source is treated as unreachable for the run.
    dead_after = 4
    ok = 0
    failed = 0

    @property
    def dead(self):
        return self.ok == 0 and self.failed >= self.dead_after

    def search(self, query, lang, region, n):
        raise NotImplementedError

    def track(self, hits):
        if hits:
            self.ok += 1
        else:
            self.failed += 1
        return hits

    def hits(self, query, lang, region, n):
        if self.dead:
            return []
        try:
            found = self.search(query, lang, region, n)
            short = shorten(query) if self.shorten else ""
            if not found and short and short != query:
                found = self.search(short, lang, region, n)
            return self.track([Hit(u, t, lang, region, f"{self.name}:{lang}:{region}") for u, t in found])
        except Exception:
            return self.track([])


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


def strip_html(s):
    return html.unescape(re.sub(r"<[^>]+>", " ", s or "")).strip()


class RichSource(Source):
    """A source whose results already carry the text (posts, comments, abstracts)."""

    def hits(self, query, lang, region, n):
        if self.dead:
            return []
        try:
            found = self.items(query, lang, region, n)
            short = shorten(query) if self.shorten else ""
            if not found and short and short != query:
                found = self.items(short, lang, region, n)
        except Exception:
            return self.track([])
        arm = f"{self.name}:{lang}:{region}"
        return self.track([Hit(i["url"], i.get("title", ""), lang, region, arm, i.get("text", ""), i.get("domain", ""), i.get("kind", "")) for i in found])

    def items(self, query, lang, region, n):
        raise NotImplementedError


class HackerNewsSource(RichSource):
    """Hacker News stories and comments via the public Algolia API. Each commenter counts as its own source."""

    name = "hn"
    langs = ("en",)

    def items(self, query, lang, region, n):
        out = []
        for tag, k in (("story", max(1, n // 2)), ("comment", max(2, n - n // 2))):
            d = json.loads(get(f"https://hn.algolia.com/api/v1/search?{up.urlencode({'query': query, 'tags': tag, 'hitsPerPage': k})}"))
            for h in d.get("hits", []):
                who = h.get("author") or "anon"
                item = f"https://news.ycombinator.com/item?id={h['objectID']}"
                if h.get("comment_text"):
                    out.append({"url": item, "title": h.get("story_title") or "", "text": f"Comment on: {h.get('story_title') or ''}\n\n{strip_html(h['comment_text'])}", "domain": f"{who}@news.ycombinator.com", "kind": "comment"})
                elif h.get("story_text"):
                    out.append({"url": item, "title": h.get("title") or "", "text": f"{h.get('title') or ''}\n\n{strip_html(h['story_text'])}", "domain": f"{who}@news.ycombinator.com", "kind": "post"})
                elif h.get("url"):
                    out.append({"url": h["url"], "title": h.get("title") or ""})
        return out


class StackExchangeSource(RichSource):
    """Stack Exchange questions (with bodies) from evidence-minded communities. Each asker counts as its own source."""

    name = "stackexchange"
    langs = ("en",)
    sites = ("skeptics", "workplace", "economics", "health")

    def items(self, query, lang, region, n):
        out = []
        for site in self.sites:
            qs = up.urlencode({"order": "desc", "sort": "relevance", "q": query, "site": site, "filter": "withbody", "pagesize": max(1, n // 2)})
            for it in json.loads(get(f"https://api.stackexchange.com/2.3/search/advanced?{qs}")).get("items", []):
                who = (it.get("owner") or {}).get("display_name", "anon")
                out.append({"url": it["link"], "title": strip_html(it.get("title")), "text": f"{strip_html(it.get('title'))}\n\n{strip_html(it.get('body'))}", "domain": f"{strip_html(who)}@{site}.stackexchange.com", "kind": "post"})
        return out[:n]


GDELT_LANGS = {"en": "english", "fr": "french", "de": "german", "es": "spanish", "pt": "portuguese", "ar": "arabic", "zh": "chinese", "ja": "japanese", "ru": "russian", "hi": "hindi", "it": "italian", "tr": "turkish", "ko": "korean", "nl": "dutch", "pl": "polish", "id": "indonesian"}


class GDELTSource(Source):
    """Worldwide news in 65 languages via the GDELT DOC API (articles are then fetched by the reader)."""

    name = "gdelt"
    shorten = False  # search() already reduces the query to keywords
    gap = 5.5  # GDELT allows one request every 5 seconds
    _lock = threading.Lock()
    _last = 0.0

    def search(self, query, lang, region, n):
        if lang not in GDELT_LANGS:
            return []
        terms = shorten(query, 5)
        if not terms:
            return []
        with GDELTSource._lock:
            wait = GDELTSource._last + self.gap - time.time()
            if wait > 0:
                time.sleep(wait)
            GDELTSource._last = time.time()
        qs = up.urlencode({"query": f"{terms} sourcelang:{GDELT_LANGS[lang]}", "mode": "artlist", "format": "json", "maxrecords": n, "sort": "hybridrel"})
        raw = get(f"https://api.gdeltproject.org/api/v2/doc/doc?{qs}", timeout=25, headers=BROWSER_UA)
        return [(a["url"], a.get("title", "")) for a in json.loads(raw).get("articles", [])]


class OpenAlexSource(RichSource):
    """Scholarly works across every field (economics, social science, medicine...) with their abstracts."""

    name = "openalex"
    langs = ("en",)

    def items(self, query, lang, region, n):
        qs = up.urlencode({"search": query, "per_page": n, "select": "id,doi,title,abstract_inverted_index,primary_location,publication_year"})
        out = []
        for w in json.loads(get(f"https://api.openalex.org/works?{qs}")).get("results", []):
            inv = w.get("abstract_inverted_index") or {}
            if not inv:
                continue
            words = sorted((p, word) for word, ps in inv.items() for p in ps)
            loc = w.get("primary_location") or {}
            url = loc.get("landing_page_url") or w.get("doi") or w["id"]
            # The venue identifies the source better than doi.org, which would merge every paper into one "domain".
            venue = (loc.get("source") or {}).get("display_name")
            host = venue or (up.urlparse(url).hostname or "openalex.org").removeprefix("www.")
            text = f"{w.get('title') or ''} ({w.get('publication_year') or 'n.d.'})\n\nAbstract: " + " ".join(word for _, word in words)
            out.append({"url": url, "title": w.get("title") or "", "text": text, "domain": host, "kind": "abstract"})
        return out

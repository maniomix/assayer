"""Literature search (arXiv, Europe PMC) and hand-fed library folders. Import only in the online phase."""
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ALLOWED = {"export.arxiv.org", "www.ebi.ac.uk"}
ARXIV = "https://export.arxiv.org/api/query"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
UA = "research-loop/0.1"
PAUSE_S, TIMEOUT_S, MAX_FULLTEXT = 3.0, 60, 3
ERRORS = []  # error notes of the most recent search
_last = [0.0]


def _get(url, quarantine=None):
    host = urllib.parse.urlparse(url).hostname
    if host not in ALLOWED:
        raise ValueError(f"host not allowed: {host}")
    wait = _last[0] + PAUSE_S - time.time()
    if wait > 0:
        time.sleep(wait)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            body = r.read()
    finally:
        _last[0] = time.time()
    if quarantine:
        q = Path(quarantine)
        q.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%Y%m%dT%H%M%S-") + hashlib.sha256(url.encode()).hexdigest()[:10] + ".raw"
        (q / name).write_bytes(body)
    return body.decode("utf-8", "replace")


def xml_text(xml):
    try:
        text = " ".join(ET.fromstring(xml).itertext())
    except ET.ParseError:
        text = re.sub(r"<[^>]+>", " ", xml)
    return re.sub(r"\s+", " ", text).strip()


def _arxiv(query, n, quarantine):
    url = ARXIV + "?" + urllib.parse.urlencode({"search_query": "all:" + query, "start": 0, "max_results": n})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(_get(url, quarantine)).findall("a:entry", ns):
        clean = lambda tag: re.sub(r"\s+", " ", e.findtext(tag, "", ns)).strip()
        link = clean("a:id")
        out.append({"source": "arxiv", "id": link.rsplit("/", 1)[-1], "title": clean("a:title"),
                    "year": clean("a:published")[:4], "url": link, "text": clean("a:summary")})
    return out


def _europepmc(query, n, quarantine):
    url = EPMC + "/search?" + urllib.parse.urlencode({"query": query, "format": "json", "resultType": "core",
                                                      "pageSize": n})
    out, fulltexts = [], 0
    for r in json.loads(_get(url, quarantine)).get("resultList", {}).get("result", []):
        text = xml_text("<a>" + (r.get("abstractText") or "") + "</a>")
        pmcid = r.get("pmcid")
        if pmcid and r.get("isOpenAccess") == "Y" and fulltexts < MAX_FULLTEXT:
            try:
                text = xml_text(_get(f"{EPMC}/{pmcid}/fullTextXML", quarantine)) or text
                fulltexts += 1
            except Exception as e:  # keep the abstract
                ERRORS.append(f"full text {pmcid}: {type(e).__name__}")
        out.append({"source": "europepmc", "id": f"{r.get('source')}:{r.get('id')}", "title": r.get("title", ""),
                    "year": r.get("pubYear", ""), "url": f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}",
                    "text": text})
    return out


def search(query, max_results=10, quarantine=None):
    """Search both services; never raises. Error notes are left in sources.ERRORS."""
    ERRORS.clear()
    results = []
    for fn in (_arxiv, _europepmc):
        try:
            results += fn(query, max_results, quarantine)
        except Exception as e:
            ERRORS.append(f"{fn.__name__}: {type(e).__name__}: {e}"[:300])
    return [r for r in results if r.get("text")]


def ingest_folder(store, folder, line=None):
    """Add .txt/.md files dropped into a library folder by hand; returns the paper ids."""
    ids = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() not in (".txt", ".md") or not p.is_file():
            continue
        text = p.read_text(errors="replace")
        first = next((l.strip("# ").strip() for l in text.splitlines() if l.strip()), p.stem)
        ids.append(store.add_paper("library", first[:200], text, {"file": p.name, "line": line}))
    return ids

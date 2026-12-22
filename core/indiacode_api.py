"""
India Code acts, through the Legislative Department's official API on API Setu.

The website itself (indiacode.gov.in, rebuilt in July 2026) forbids automated access without
written permission, so nothing here calls it. The API needs a Client ID and an API key; how to
get them is in pipelines/README.md. Endpoints and headers follow the "IndiaCode Legislative
APIs on API Setu" user guide and directory.apisetu.gov.in/api-collection/legislative.

The rebuild gave every act a new ID, while stored documents are keyed by the old one.
KnownActs finds the stored act behind a listed one, so that it keeps its old ID and is not
stored a second time. An act it cannot decide about is reported, never guessed.
"""
import difflib
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote

import requests

from core.acts_scrape import (
    PAGE_SIZE, NeedsReview, fetch_missing_pdfs, have_pdf, load_metadata, save_pdf, walk_acts,
)
from core.acts_store import stored_ids

log = logging.getLogger(__name__)

API_ROOT = "https://apisetu.gov.in/molj/indiacode/srv/server/api"
SITE = "https://indiacode.gov.in"        # only for the links stored with an act
PDF_LINK = re.compile(rf"^{re.escape(SITE)}/bitstreams/([0-9a-f-]+)/download$")
CENTRAL = "CENTRAL"                      # name of the community holding the central acts
ACTS_COLLECTION = "Acts"                 # acts in force; amendments, rules etc. are separate

DELAY_ON_FAILURE = 45
PDF_TRIES = 3
REVIEW_FILE = "review.json"      # {"123456789/5": "new" or "same"}: a person's decisions
FIELDS = ("doc_id", "act_name", "act_number", "year", "handle_id", "pdf_url")


# ── API ────────────────────────────────────────────────────────────────────────

class AccessError(RuntimeError):
    """The API refuses this key. Asking again would not help."""


def make_session() -> requests.Session:
    client, key = os.getenv("APISETU_CLIENT_ID"), os.getenv("APISETU_API_KEY")
    if not client or not key:
        raise AccessError(
            "APISETU_CLIENT_ID and APISETU_API_KEY are not set in .env. India Code allows "
            "automated access only through its official API; pipelines/README.md says how to "
            "get a key.")
    session = requests.Session()
    session.headers.update({"Accept": "application/json",
                            "X-APISETU-CLIENTID": client, "X-APISETU-APIKEY": key})
    return session


def api_get(session, path: str, timeout: int = 60, **params) -> Optional[requests.Response]:
    """One GET. None if it failed, after waiting."""
    wait = DELAY_ON_FAILURE
    try:
        # Never follow a redirect: it would send the key to another host
        resp = session.get(API_ROOT + path, params=params, timeout=timeout,
                           allow_redirects=False)
        if resp.status_code in (401, 403):
            raise AccessError(f"API Setu refused {path} (HTTP {resp.status_code}): check the "
                              "Client ID, the key, its allowed IPs and the subscription")
        if resp.status_code == 200:
            return resp
        problem = f"HTTP {resp.status_code}"
        retry_after = resp.headers.get("Retry-After", "")
        if retry_after.isdigit():
            wait = int(retry_after)
    except requests.RequestException as e:
        problem = type(e).__name__
    log.warning("%s failed (%s), waiting %ds", path, problem, wait)
    time.sleep(wait)
    return None


def get_json(session, path: str, **params) -> Optional[Dict]:
    resp = api_get(session, path, **params)
    if resp is None:
        return None
    try:
        return resp.json()
    except ValueError:
        log.warning("%s did not answer with JSON", path)
        return None


def acts_collection(session, community: str) -> str:
    """UUID of the collection of acts of a state, or of CENTRAL."""
    def named(path: str, kind: str, name: str) -> Dict:
        data = None
        for _ in range(3):
            data = get_json(session, path, page=0, size=100)
            if data is not None:
                break
        if data is None:
            raise RuntimeError(f"the API did not list {kind}")
        found = [x for x in data.get("_embedded", {}).get(kind, [])
                 if x["name"].strip().lower() == name.lower()]
        if len(found) != 1:
            raise RuntimeError(f"expected one of {kind} named {name!r}, found {len(found)}")
        return found[0]

    top = named("/core/communities", "communities", community)
    return named(f"/core/communities/{top['uuid']}/collections", "collections",
                 ACTS_COLLECTION)["uuid"]


# ── listed act -> metadata ─────────────────────────────────────────────────────

def _first(item: Dict, field: str) -> str:
    values = item.get("metadata", {}).get(field) or [{}]
    return (values[0].get("value") or "").strip()


def _year(text) -> Optional[int]:
    m = re.search(r"\b(1[789]\d{2}|20\d{2})\b", str(text or ""))
    return int(m.group(1)) if m else None


def _is_hindi(name: str) -> bool:
    return "hindi" in name.lower() or bool(re.match(r"h\d", name, re.I))


def english_pdf(item: Dict) -> Optional[Dict]:
    """The act's English PDF. KeyError if the API did not say which files the act has."""
    for bundle in item["_embedded"]["bundles"]["_embedded"]["bundles"]:
        if bundle["name"] == "ORIGINAL":
            for f in bundle["_embedded"]["bitstreams"]["_embedded"]["bitstreams"]:
                if f["name"].lower().endswith(".pdf") and not _is_hindi(f["name"]):
                    return f
    return None


def act_metadata(item: Dict) -> Dict:
    title, number = _first(item, "dc.title"), _first(item, "dc.identifier.act_number")
    if not title:
        raise ValueError("no title")
    pdf = english_pdf(item)
    return {
        "act_name":   title,
        "handle_id":  item["handle"],
        "act_number": number,
        "year":       (_year(_first(item, "dc.date.act_year"))
                       or _year(_first(item, "dc.date.enact_date")) or _year(title)),
        "pdf_url":    f"{SITE}/bitstreams/{pdf['uuid']}/download" if pdf else "",
        "pdf_exists": bool(pdf),
        "pdf_name":   pdf["name"] if pdf else "",
        "source_url": f"{SITE}/handle/{item['handle']}",
        "site_handle": item["handle"],
    }


# ── acts we already have ───────────────────────────────────────────────────────

def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip().removeprefix("the ")


def _pdf_name(act: Dict) -> str:
    if not act.get("pdf_name") and PDF_LINK.match(act.get("pdf_url") or ""):
        return ""      # links of the new site do not carry the file name
    return (act.get("pdf_name") or unquote((act.get("pdf_url") or "").rsplit("/", 1)[-1])).lower()


class KnownActs:
    """Finds the act we already have behind an act of the new site."""

    def __init__(self, acts: Iterable[Dict]):
        self.acts: Dict[str, Dict] = {}
        for act in acts:
            self.acts.setdefault(act["handle_id"], act)
        self._taken: Dict[str, str] = {}    # our handle -> handle on the site

    def match(self, new: Dict) -> Optional[str]:
        """Our handle for the act, or None if it is new. NeedsReview if that is unclear."""
        site = new["handle_id"]
        for ours, theirs in self._taken.items():
            if theirs == site:
                return ours
        title, pdf = _norm(new["act_name"]), _pdf_name(new)
        number, year = str(new["act_number"]), _year(new["year"])
        sure: List[Tuple[int, str]] = []
        unsure: List[str] = []
        for handle, act in self.acts.items():
            if act.get("site_handle") == site:
                sure.append((9, handle))
                continue
            theirs = _norm(act["act_name"])
            same_title = theirs == title
            same_pdf = bool(pdf) and _pdf_name(act) == pdf
            same_year = _year(act["year"]) == year
            same_number = str(act["act_number"]) == number
            if same_year and same_number and (same_title or same_pdf):
                sure.append((same_title + 2 * same_pdf, handle))
            elif ((same_title and (same_year or same_pdf)) or (same_pdf and same_year)
                  or (same_year and same_number
                      and difflib.SequenceMatcher(None, theirs, title).ratio() > 0.85)):
                unsure.append(handle)
        free = [(score, h) for score, h in sure if h not in self._taken]
        if free:
            # Some acts are stored twice: any copy will do, the best match first
            ours = max(free, key=lambda x: x[0])[1]
            self._taken[ours] = site
            return ours
        if sure or unsure:
            raise NeedsReview("may be the same act as " + ", ".join(
                self.acts[h].get("doc_id") or h for h in ([h for _, h in sure] + unsure)[:5]))
        if site in self.acts:
            raise NeedsReview(f"its ID {site} belongs to another act we have: "
                              f"{self.acts[site]['act_name']}")
        return None


def stored_acts(fs, root: str, cache: Path) -> List[Dict]:
    """Metadata of every act under root in ADLS (read-only).

    Only the start of each file is read, as the metadata comes before the text. The result is
    kept in cache, so later runs read only acts that were added.
    """
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}

    def read(path: str) -> Dict:
        head = fs.get_file_client(path).download_file(offset=0, length=6000).readall()
        text, act = head.decode("utf-8", "ignore"), {}
        for field in FIELDS + ("site_handle",):
            m = re.search(rf'"{field}":\s*("(?:[^"\\]|\\.)*"|[^,\n}}]+)', text)
            act[field] = json.loads(m.group(1)) if m else ""
        if not act["handle_id"] or not act["act_name"]:
            raise RuntimeError(f"cannot read the act metadata in {path}")
        return act

    paths = [p.name for p in fs.get_paths(path=root, recursive=True)
             if not p.is_directory and p.name.endswith(".json") and p.content_length
             and not p.name.rsplit("/", 1)[-1].startswith("_")]
    missing = [p for p in paths if p not in known]
    if missing:
        log.info("Reading the metadata of %d stored acts", len(missing))
        with ThreadPoolExecutor(max_workers=24) as pool:
            known.update(zip(missing, pool.map(read, missing)))
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_name(cache.name + ".part")
        part.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
        os.replace(part, cache)
    return [known[p] for p in paths]


# ── what walk_acts() needs ─────────────────────────────────────────────────────

class NoFileList(RuntimeError):
    """The API lists acts without their files, so no PDF can be found."""


class ActSource:
    """The acts of one collection, in the form core.acts_scrape.walk_acts() asks for."""

    def __init__(self, session, collection: str, known: KnownActs, extra: Dict = None,
                 decisions: Dict[str, str] = None):
        self.decisions = decisions or {}
        self.session, self.collection, self.known = session, collection, known
        self.extra = extra or {}
        self.total: Optional[int] = None
        self._acts: Dict[str, object] = {}     # URL -> metadata, or why there is none
        self._moved: Dict[str, str] = {}       # PDF link on the old site -> the new one

    def list_page(self, offset: int):
        log.info("Acts from %d …", offset)
        data = get_json(self.session, "/discover/search/objects", scope=self.collection,
                        dsoType="item", sort="dc.title,asc", page=offset // PAGE_SIZE,
                        size=PAGE_SIZE, embed="bundles/bitstreams")
        try:
            result = data["_embedded"]["searchResult"]
            page = result["page"]
            if page["size"] != PAGE_SIZE:      # offsets would skip acts
                raise ValueError(f"asked for pages of {PAGE_SIZE}, got {page['size']}")
            items = [o["_embedded"]["indexableObject"]
                     for o in result.get("_embedded", {}).get("objects", [])]
            # "embed" is a DSpace option that API Setu's documentation does not mention
            if items and not any("bundles" in i.get("_embedded", {}) for i in items):
                raise NoFileList(
                    "API Setu ignores embed=bundles/bitstreams, and none of its documented calls "
                    "says which PDF belongs to an act. Ask the Legislative Department how to "
                    "get the file IDs of an act.")
            self.total = page["totalElements"] - sum(d == "same" for d in self.decisions.values())
            urls = [url for url in map(self._add, items) if url]
            return urls, page["number"] + 1 < page["totalPages"]
        except (KeyError, TypeError, ValueError) as e:
            if data is not None:
                log.warning("Unexpected answer from the API: %r", e)
            return None

    def _add(self, item: Dict) -> str:
        """Remember a listed act. Returns its URL, which carries our ID for it."""
        url = f"{SITE}/handle/{item['handle']}"
        try:
            meta = {**act_metadata(item), **self.extra}
            try:
                ours = self.known.match(meta)
            except NeedsReview:
                decision = self.decisions.get(item["handle"])
                if decision == "same":
                    return ""
                if decision != "new" or item["handle"] in self.known.acts:
                    raise
                ours = None
            if ours:
                old = self.known.acts[ours]
                if old.get("pdf_url") and meta["pdf_url"]:
                    self._moved[old["pdf_url"]] = meta["pdf_url"]
                meta["handle_id"] = ours
                url = f"{SITE}/handle/{ours}"
            self._acts[url] = meta
        except NeedsReview as e:
            url += "/review"      # or it would pass for an act of ours with the same ID
            self._acts[url] = e
        except (KeyError, TypeError, ValueError) as e:
            log.error("Act %s: unexpected data from the API: %r", item["handle"], e)
            url += "/unreadable"
            self._acts[url] = None
        return url

    def act_page(self, url: str) -> Optional[Dict]:
        act = self._acts[url]
        if isinstance(act, NeedsReview):
            raise act
        return act

    def fetch_pdf(self, pdf_url: str, dest: Path) -> bool:
        return fetch_pdf(self.session, self._moved.get(pdf_url, pdf_url), dest)


def fetch_pdf(session, pdf_url: str, dest: Path) -> bool:
    if have_pdf(dest):
        return True
    link = PDF_LINK.match(pdf_url)
    if not link:
        log.error("No longer available: %s (a run without --pdfs-only finds its new link)",
                  pdf_url)
        return False
    for _ in range(PDF_TRIES):
        resp = api_get(session, f"/core/{link.group(1)}/content", timeout=120)
        if resp is None:
            continue
        try:
            save_pdf(resp, dest)
            log.info("  PDF saved: %s (%d KB)", dest.name, dest.stat().st_size // 1024)
            return True
        except (OSError, ValueError, requests.RequestException) as e:
            log.warning("Download failed for %s: %s", dest.name, e)
    return False


def scrape_collection(session, community: str, out_dir: Path, fs, app_root: str,
                      processed_root: str, *, extra: Dict = None, metadata_only: bool = False,
                      pdfs_only: bool = False, start_offset: int = 0) -> bool:
    """Bring out_dir up to date with one collection of acts. True if nothing is missing."""
    metadata = out_dir / "metadata.jsonl"
    if pdfs_only:
        if not metadata.exists():
            log.error("No metadata.jsonl in %s — run without --pdfs-only first", out_dir)
            return False
        return fetch_missing_pdfs(out_dir, lambda u, d: fetch_pdf(session, u, d)) == 0

    stored = stored_acts(fs, app_root, out_dir / "_stored_acts.json")
    log.info("%d acts already in storage", len(stored))
    processed = stored_ids(fs, processed_root)
    review = out_dir / REVIEW_FILE
    source = ActSource(session, acts_collection(session, community),
                       KnownActs(stored + load_metadata(metadata)), extra,
                       json.loads(review.read_text(encoding="utf-8")) if review.exists() else {})
    status = walk_acts(
        out_dir, source.list_page, source.act_page, source.fetch_pdf,
        metadata_only=metadata_only, start_offset=start_offset // PAGE_SIZE * PAGE_SIZE,
        page_delay=5, act_delay=0, pdf_delay=6, expected=lambda: source.total,
        # Their text is stored, and processing skips them
        no_pdf={a["handle_id"] for a in stored if a["doc_id"] in processed},
    )
    return status["complete"]

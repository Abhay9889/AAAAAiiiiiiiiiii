"""Public-data downloaders. No pretrained weights, no LLM outputs — human-written
public data only, with provenance (source / URL / license) attached to every doc.

Supported transports
--------------------
* **Wikipedia API** — rate-limited, batched ``prop=extracts`` calls. Also used
  for search-driven domain data (``list=search``) and category listing.
* **HuggingFace-hosted files** — discovered at runtime via the HF tree API
  (so we never hardcode shard filenames that go stale), then streamed with
  HTTP Range resume and an on-disk cache.
* **Plain URLs** — JSONL / TXT with resume + caching (TinyStories, Dolly...).

Every download is resumable: partial files land in ``*.part`` and are resumed
with a ``Range`` header, because Colab sessions die mid-download.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import logging
import pathlib
import time
import typing as T

import requests

from .cleaning import Document

log = logging.getLogger(__name__)

__all__ = [
    "SourceSpec",
    "SOURCES",
    "stream_download",
    "resolve_hf_files",
    "WikipediaAPI",
    "iter_source",
    "iter_jsonl_file",
    "iter_jsonl_gz_file",
    "iter_text_file",
    "iter_parquet_files",
]

USER_AGENT = "MiniMind/0.1 (educational mini-LLM; contact: local-dev)"


# --------------------------------------------------------------------------- #
# Source registry — provenance lives here, not in the callers
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str                      # wikipedia_api | hf_files | url
    license: str
    license_url: str = ""
    # hf_files
    repo: str = ""
    subdir: str = ""
    exts: tuple[str, ...] = (".parquet",)
    max_files: int | None = None
    # Optional byte cap forwarded to stream_download (small smoke runs only).
    # IMPORTANT: only set this for JSONL / text sources — a byte-truncated
    # parquet file is unreadable (footer + row groups get cut off). Parquet
    # sources therefore leave it None and simply pick one full shard instead.
    max_bytes: int | None = None
    # hf_files fallback if the primary repo/format resolves or downloads badly
    fallback_repo: str = ""
    fallback_subdir: str = ""
    fallback_exts: tuple[str, ...] = (".parquet",)
    fallback_format: str = "parquet"   # jsonl | jsonl_gz | parquet | text
    # url
    urls: tuple[str, ...] = ()
    format: str = "jsonl"          # jsonl | jsonl_gz | parquet | text
    # wikipedia
    wiki_queries: tuple[str, ...] = ()
    wiki_random: int = 0
    wiki_category: str = ""
    kind_doc: str = "text"         # Document.kind


SOURCES: dict[str, SourceSpec] = {
    "wikipedia": SourceSpec(
        name="wikipedia",
        kind="wikipedia_api",
        license="CC BY-SA 4.0",
        license_url="https://en.wikipedia.org/wiki/Wikipedia:Text_of_the_Creative_Commons_Attribution-ShareAlike_4.0_International_License",
        wiki_random=500,
    ),
    "fineweb_edu": SourceSpec(
        name="fineweb_edu",
        kind="hf_files",
        license="CC BY 4.0",
        license_url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        repo="HuggingFaceFW/fineweb-edu",
        # Every shard here is ~2.1 GB; the smallest in the repo is
        # sample/10BT/013_00000.parquet (~540 MB). There is no small file, and
        # parquet cannot be byte-capped (truncation makes it unreadable), so we
        # keep exactly one shard. For a first Colab smoke run, DROP this source
        # from cfg.data.sources and use wikipedia / tinystories / dolly instead.
        # For real training use subdir="data" and raise max_files.
        subdir="sample/10BT",
        exts=(".parquet",),
        max_files=1,
        format="parquet",
    ),
    "code_parrot": SourceSpec(
        name="code_parrot",
        kind="hf_files",
        license="see dataset card (permissive licences only); fallback Apache-2.0",
        license_url="https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid",
        repo="codeparrot/codeparrot-clean-valid",
        # The clean-valid corpus ships as a single .json.gz at the repo ROOT
        # (file-000000000054.json.gz, ~142 MB); there is no data/ dir.
        subdir="",
        exts=(".json.gz",),
        max_files=1,
        format="jsonl_gz",
        # If the primary format is missing/unavailable, fall back to the
        # Apache-2.0 parquet release from the same codeparrot project.
        fallback_repo="codeparrot/github-code-clean",
        fallback_subdir="data",
        fallback_exts=(".parquet",),
        fallback_format="parquet",
        kind_doc="code",
    ),
    "tinystories": SourceSpec(
        name="tinystories",
        kind="url",
        license="CC BY-NC 4.0 (verify on dataset card)",
        license_url="https://huggingface.co/datasets/roneneldan/TinyStories",
        urls=(
            "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/data/TinyStories-train.txt",
            "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        ),
        format="text",
    ),
    "dolly": SourceSpec(
        name="dolly",
        kind="hf_files",
        license="CC BY-SA 3.0",
        license_url="https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        repo="databricks/databricks-dolly-15k",
        subdir="",
        exts=(".jsonl",),
        max_files=1,
        format="jsonl",
        kind_doc="instruction",
    ),
    "oasst": SourceSpec(
        name="oasst",
        kind="hf_files",
        license="Apache 2.0",
        license_url="https://huggingface.co/datasets/OpenAssistant/oasst1",
        repo="OpenAssistant/oasst1",
        subdir="",
        exts=(".parquet",),
        max_files=2,
        format="parquet",
        kind_doc="instruction",
    ),
}


# --------------------------------------------------------------------------- #
# Resumable download with on-disk cache
# --------------------------------------------------------------------------- #
def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _part_path(dest: pathlib.Path, url: str) -> pathlib.Path:
    """Part file unique to ``url``.

    Two mirrors can share a basename (TinyStories' two URLs both end in
    ``TinyStories-train.txt``); a single shared ``.part`` would let mirror 2
    resume mirror 1's bytes from a different server and corrupt the result.
    """
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return dest.with_name(f"{dest.name}.{digest}.part")


def stream_download(
    url: str,
    dest: str | pathlib.Path,
    *,
    max_bytes: int | None = None,
    resume: bool = True,
    timeout: int = 60,
    retries: int = 4,
    session: requests.Session | None = None,
) -> pathlib.Path:
    """Download ``url`` to ``dest`` with Range-resume and atomic rename.

    Partial content goes to ``<name>.<url-hash>.part`` so an interrupted Colab
    run can resume, while mirrors sharing a basename never share a part file.
    A ``.done`` sidecar (size + source URL) guards the cache: an existing
    ``dest`` without a matching marker is re-downloaded instead of being
    silently accepted. ``max_bytes`` caps the transfer (used for smoke runs).
    """
    dest = pathlib.Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.with_name(dest.name + ".done")

    def _is_complete() -> bool:
        if not (dest.exists() and done.exists()):
            return False
        try:
            recorded_size, recorded_url = done.read_text(encoding="utf-8").split("\t", 1)
            size = dest.stat().st_size
            return (
                int(recorded_size) == size
                and recorded_url == url
                and (max_bytes is None or size <= max_bytes)
            )
        except (OSError, ValueError):
            return False

    if _is_complete():
        log.debug("cache hit: %s (%d bytes)", dest, dest.stat().st_size)
        return dest

    part = _part_path(dest, url)
    sess = session or _session()
    offset = part.stat().st_size if (resume and part.exists()) else 0

    for attempt in range(retries):
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with sess.get(url, stream=True, timeout=timeout, headers=headers) as resp:
                if resp.status_code == 416:            # offset past EOF — restart
                    part.unlink(missing_ok=True)
                    offset = 0
                    continue
                if resp.status_code == 404:
                    raise FileNotFoundError(f"404 for {url}")
                resp.raise_for_status()
                mode = "ab" if (offset and resp.status_code == 206) else "wb"
                if mode == "wb":
                    offset = 0
                written = offset
                with part.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        written += len(chunk)
                        if max_bytes is not None and written >= max_bytes:
                            break
                if max_bytes is None or written < max_bytes:
                    part.replace(dest)                 # atomic on same volume
                    done.write_text(f"{written}\t{url}", encoding="utf-8")
                    log.info("downloaded %s (%.1f MB)", dest.name, written / 1e6)
                    return dest
                # capped smoke download: keep the .part for further resuming
                return part
        except (requests.ConnectionError, requests.Timeout) as exc:
            wait = 2**attempt
            log.warning("download retry %d/%d for %s (%s)", attempt + 1, retries, url, exc)
            time.sleep(wait)
        except FileNotFoundError:
            raise
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code in (403, 429):
                time.sleep(5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"failed to download {url} after {retries} attempts")


# --------------------------------------------------------------------------- #
# HuggingFace file discovery (avoids hardcoding shard paths)
# --------------------------------------------------------------------------- #
def resolve_hf_files(
    repo: str,
    *,
    subdir: str = "",
    exts: tuple[str, ...] = (".parquet",),
    max_files: int | None = None,
    revision: str = "main",
    session: requests.Session | None = None,
    recursive: bool = True,
    max_dirs: int = 64,
) -> list[dict]:
    """List downloadable files in an HF dataset repo via the tree API.

    Many datasets nest shards (e.g. fineweb-edu has ``data/CC-MAIN-*/``), so we
    walk directories breadth-first and stop as soon as we have a healthy
    surplus of candidates — listing all of fineweb-edu would take 100+ calls.
    Returns ``[{"path": ..., "size": ...}, ...]`` sorted by size (smallest
    first, so a smoke run grabs a usable file quickly).
    """
    sess = session or _session()
    base = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}"

    def _list(path: str) -> list[dict]:
        url = f"{base}/{path}" if path else base
        entries: list[dict] = []
        while url:
            resp = sess.get(url, timeout=30)
            if resp.status_code == 404:
                raise FileNotFoundError(f"HF path not found: {repo}/{path}")
            resp.raise_for_status()
            entries.extend(resp.json())
            link = resp.headers.get("Link", "")
            # HF may list e.g. rel="last" before rel="next"; only follow the
            # entry actually marked next, never just the first <...> in the
            # header (which can be a different relation entirely).
            url = None
            for entry in link.split(","):
                target, *params = entry.split(";")
                if any(p.strip().lower() in ('rel="next"', "rel=next") for p in params):
                    target = target.strip()
                    if target.startswith("<") and target.endswith(">"):
                        url = target[1:-1]
                        break
        return entries

    queue: list[str] = [subdir]
    files: list[dict] = []
    visited = 0
    want = max(max_files * 8, 32) if max_files else 64
    while queue and visited < max_dirs and len(files) < want:
        current = queue.pop(0)
        visited += 1
        for entry in _list(current):
            path = str(entry.get("path", ""))
            if entry.get("type") == "directory":
                if recursive:
                    queue.append(path)
            elif entry.get("type") == "file" and any(path.endswith(e) for e in exts):
                files.append(entry)

    files.sort(key=lambda e: int(e.get("size", 0)))
    if max_files:
        files = files[:max_files]
    log.info(
        "resolved %d file(s) in %s/%s (walked %d dirs)", len(files), repo, subdir, visited
    )
    return files


def hf_resolve_url(repo: str, path: str, revision: str = "main") -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


# --------------------------------------------------------------------------- #
# Wikipedia API
# --------------------------------------------------------------------------- #
class WikipediaAPI:
    """Thin, polite client for the MediaWiki API (1 req/s by default).

    Wikimedia asks for a descriptive User-Agent and sane rate limits; both are
    enforced here so a long Colab download doesn't get us throttled/banned.
    """

    def __init__(
        self,
        lang: str = "en",
        rate_rps: float = 1.0,
        timeout: int = 30,
        session: requests.Session | None = None,
    ) -> None:
        self.lang = lang
        self.api = f"https://{lang}.wikipedia.org/w/api.php"
        self.timeout = timeout
        self.session = session or _session()
        self._min_interval = 1.0 / max(rate_rps, 0.05)
        self._last_call = 0.0

    # -- low level -------------------------------------------------------- #
    def _throttle(self) -> None:
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _get(self, params: dict, *, retries: int = 6) -> dict:
        params = {**params, "format": "json", "formatversion": "2"}
        last_exc: Exception | None = None
        last_status: int | None = None
        for attempt in range(retries):
            self._throttle()
            try:
                resp = self.session.get(self.api, params=params, timeout=self.timeout)
                if resp.status_code in (429, 503, 500, 502, 504):
                    last_status = resp.status_code
                    time.sleep(min(2 ** (attempt + 1), 30))   # back off, then retry
                    continue
                resp.raise_for_status()
                data = resp.json()
                if "error" in data:
                    raise RuntimeError(f"MediaWiki error: {data['error']}")
                return data
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                time.sleep(2**attempt)
        if last_status is not None:
            raise RuntimeError(f"HTTP {last_status} from MediaWiki API (rate limited / server busy)")
        raise RuntimeError(f"wikipedia request failed after {retries}: {last_exc}")

    # -- public API ------------------------------------------------------- #
    def random_titles(self, limit: int = 20) -> list[str]:
        data = self._get(
            {"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": limit}
        )
        return [r["title"] for r in data.get("query", {}).get("random", [])]

    def search(self, query: str, limit: int = 20) -> list[str]:
        data = self._get(
            {"action": "query", "list": "search", "srsearch": query, "srlimit": limit}
        )
        return [r["title"] for r in data.get("query", {}).get("search", [])]

    def category_members(self, category: str, limit: int = 500) -> list[str]:
        data = self._get(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{category}",
                "cmlimit": min(limit, 500),
                "cmtype": "page",
            }
        )
        return [m["title"] for m in data.get("query", {}).get("categorymembers", [])]

    def extracts(self, titles: list[str]) -> list[dict]:
        """Fetch plain-text extracts for up to 20 titles (auto-falls back to 1)."""
        if not titles:
            return []
        out: list[dict] = []
        for start in range(0, len(titles), 20):
            batch = titles[start : start + 20]
            params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "plain",
                "exlimit": len(batch),
                "titles": "|".join(batch),
            }
            try:
                data = self._get(params)
            except RuntimeError:
                # some wikis restrict exlimit>1 for full-text extracts
                params["exlimit"] = 1
                data = self._get(params)
                for title in batch:
                    out.extend(self._extracts_one(title))
                continue
            for page in data.get("query", {}).get("pages", []):
                text = page.get("extract")
                if page.get("missing") or not text:
                    continue
                out.append(
                    {
                        "title": page.get("title", ""),
                        "text": text,
                        "url": self.page_url(page.get("title", "")),
                    }
                )
        return out

    def _extracts_one(self, title: str) -> list[dict]:
        data = self._get(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exlimit": 1,
                "titles": title,
            }
        )
        for page in data.get("query", {}).get("pages", []):
            text = page.get("extract")
            if text and not page.get("missing"):
                return [{"title": page.get("title", ""), "text": text, "url": self.page_url(title)}]
        return []

    def page_url(self, title: str) -> str:
        return f"https://{self.lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"


def iter_wikipedia(spec: SourceSpec, cfg, api: WikipediaAPI | None = None) -> T.Iterator[Document]:
    """Yield Wikipedia articles as :class:`Document` objects.

    One round = a search/random title batch -> extract fetch (chunks of 20).
    Three consecutive fruitless rounds terminate the stream, so the loop can
    never spin forever on an API that keeps returning duplicates.
    """
    api = api or WikipediaAPI(
        lang=cfg.data.language, rate_rps=cfg.tools.search.rate_limit_rps
    )
    seen: set[str] = set()
    total = 0
    max_docs = cfg.data.max_docs
    empty_rounds = 0

    while max_docs is None or total < max_docs:
        titles: list[str] = []
        if spec.wiki_queries:
            titles += api.search(spec.wiki_queries[total % len(spec.wiki_queries)], limit=20)
        if spec.wiki_random:
            titles += api.random_titles(limit=20)
        if spec.wiki_category:
            titles += api.category_members(spec.wiki_category)[:40]
        # de-dup preserving order, drop already-fetched pages
        titles = [t for t in dict.fromkeys(titles) if t not in seen]

        if not titles:
            empty_rounds += 1
            if empty_rounds >= 3:
                log.info("wikipedia: no new titles in %d rounds, stopping", empty_rounds)
                return
            continue
        empty_rounds = 0

        for start in range(0, len(titles), 20):
            for item in api.extracts(titles[start : start + 20]):
                seen.add(item["title"])
                total += 1
                yield Document(
                    text=item["text"],
                    source=spec.name,
                    url=item["url"],
                    title=item["title"],
                    license=spec.license,
                    kind=spec.kind_doc,
                )
                if max_docs is not None and total >= max_docs:
                    return


# --------------------------------------------------------------------------- #
# File-format iterators
# --------------------------------------------------------------------------- #
def iter_jsonl_file(path: str | pathlib.Path, *, limit: int | None = None) -> T.Iterator[dict]:
    """Yield parsed JSON objects from a JSONL file (streamed, never fully read)."""
    n = 0
    with pathlib.Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if limit and n >= limit:
                return


def iter_jsonl_gz_file(path: str | pathlib.Path, *, limit: int | None = None) -> T.Iterator[dict]:
    """Yield parsed JSON objects from a gzip-compressed JSONL file (streamed).

    Used by gz-only corpora such as codeparrot-clean-valid (``file-*.json.gz``).
    ``errors="replace"`` keeps stray non-UTF-8 bytes in source code from
    killing an otherwise good line.
    """
    n = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            if limit and n >= limit:
                return


def iter_text_file(
    path: str | pathlib.Path, *, sep: str = "\n\n", min_chars: int = 200, limit: int | None = None
) -> T.Iterator[str]:
    """Yield documents from a large text file split on blank lines."""
    n = 0
    buf: list[str] = []
    with pathlib.Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for chunk in _read_chunks(fh, size=1 << 20):
            buf.append(chunk)
            parts = "".join(buf).split(sep)
            buf = [parts.pop()]          # keep the tail; separator may straddle chunks
            for part in parts:
                if len(part.strip()) < min_chars:
                    continue
                yield part.strip()
                n += 1
                if limit and n >= limit:
                    return
    tail = "".join(buf).strip()
    if tail and len(tail) >= min_chars and not (limit and n >= limit):
        yield tail


def _read_chunks(fh: T.IO[str], size: int) -> T.Iterator[str]:
    while True:
        chunk = fh.read(size)
        if not chunk:
            return
        yield chunk


def iter_parquet_files(
    paths: T.Sequence[str | pathlib.Path], *, limit: int | None = None
) -> T.Iterator[dict]:
    """Yield rows from parquet files (requires pyarrow — preinstalled on Colab)."""
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "pyarrow is required for parquet sources — run `%pip install pyarrow` "
            "(Colab ships it by default)"
        ) from exc

    n = 0
    for path in paths:
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=1024):
            rows = batch.to_pylist()
            for row in rows:
                yield row
                n += 1
                if limit and n >= limit:
                    return


_TEXT_KEYS = ("text", "content", "code", "output", "response", "body")


def _row_to_document(row: dict, spec: SourceSpec) -> Document | None:
    """Pull human-written text out of a heterogeneous row, keeping provenance."""
    if spec.kind_doc == "instruction":
        # Dolly / OASST style: build one document per exchange
        parts = [
            str(row[k]).strip()
            for k in ("instruction", "context", "response", "text", "prompt")
            if isinstance(row.get(k), str) and row.get(k, "").strip()
        ]
        if not parts:
            return None
        text = "\n\n".join(parts)
    else:
        text = next(
            (str(row[k]) for k in _TEXT_KEYS if isinstance(row.get(k), str) and len(row[k]) > 40),
            "",
        )
        if not text:
            return None
    return Document(
        text=text,
        source=spec.name,
        url=str(row.get("url") or row.get("document_url") or ""),
        title=str(row.get("title") or row.get("id") or ""),
        license=spec.license,
        kind=spec.kind_doc,
        meta={"language": row.get("language")} if row.get("language") else {},
    )


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def iter_source(
    name: str,
    cfg,
    *,
    workdir: str | pathlib.Path | None = None,
    limit: int | None = None,
) -> T.Iterator[Document]:
    """Yield raw (uncleaned) documents for one configured source.

    Download failures on one source never kill the run: they are logged and the
    source is skipped, because a Colab session is too expensive to lose over a
    single 404.
    """
    if name not in SOURCES:
        raise KeyError(f"unknown source {name!r}; known: {sorted(SOURCES)}")
    spec = SOURCES[name]
    workdir = pathlib.Path(workdir or cfg.data.raw_dir)
    workdir.mkdir(parents=True, exist_ok=True)
    produced = 0
    cap = limit or cfg.data.max_docs
    fmt = spec.format                 # may switch to fallback_format below

    def _cap_reached() -> bool:
        return cap is not None and produced >= cap

    try:
        if spec.kind == "wikipedia_api":
            for doc in iter_wikipedia(spec, cfg):
                yield doc
                produced += 1
                if _cap_reached():
                    return
            return

        if spec.kind == "url":
            paths = []
            last_exc: Exception | None = None
            for url in spec.urls:
                try:
                    paths.append(
                        stream_download(
                            url,
                            workdir / pathlib.PurePosixPath(url).name,
                            max_bytes=spec.max_bytes,
                        )
                    )
                    break
                except Exception as exc:  # try the next mirror
                    last_exc = exc
                    log.warning("url failed for %s: %s", url, exc)
            if not paths:
                raise RuntimeError(f"all URLs failed for {spec.name}: {last_exc}")

        else:  # hf_files
            def _fetch(repo: str, subdir: str, exts: tuple[str, ...]) -> list[pathlib.Path]:
                files = resolve_hf_files(
                    repo, subdir=subdir, exts=exts, max_files=spec.max_files
                )
                if not files:
                    raise RuntimeError(f"no files matching {exts} in {repo}/{subdir}")
                # max_bytes is deliberately NOT used for parquet: a byte-capped
                # parquet cannot be opened at all. Parquet specs keep it None
                # and select a single full shard via max_files instead.
                return [
                    stream_download(
                        hf_resolve_url(repo, f["path"]),
                        workdir / pathlib.PurePosixPath(str(f["path"])).name,
                        max_bytes=spec.max_bytes,
                    )
                    for f in files
                ]

            try:
                paths = _fetch(spec.repo, spec.subdir, spec.exts)
            except Exception as exc:
                if not spec.fallback_repo:
                    raise
                log.warning(
                    "source %s: primary %s/%s (%s) failed (%s); using fallback %s",
                    name, spec.repo, spec.subdir, "/".join(spec.exts), exc, spec.fallback_repo,
                )
                fmt = spec.fallback_format
                paths = _fetch(spec.fallback_repo, spec.fallback_subdir, spec.fallback_exts)

        if fmt == "parquet":
            for row in iter_parquet_files(paths, limit=cap):
                doc = _row_to_document(row, spec)
                if doc:
                    yield doc
                    produced += 1
                if _cap_reached():
                    return
        elif fmt == "jsonl":
            for path in paths:
                for row in iter_jsonl_file(path, limit=cap):
                    doc = _row_to_document(row, spec)
                    if doc:
                        yield doc
                        produced += 1
                    if _cap_reached():
                        return
        elif fmt == "jsonl_gz":
            for path in paths:
                for row in iter_jsonl_gz_file(path, limit=cap):
                    doc = _row_to_document(row, spec)
                    if doc:
                        yield doc
                        produced += 1
                    if _cap_reached():
                        return
        else:  # text
            for path in paths:
                for text in iter_text_file(path, limit=cap):
                    yield Document(
                        text=text,
                        source=spec.name,
                        url=spec.urls[0] if spec.urls else "",
                        title=pathlib.Path(path).stem,
                        license=spec.license,
                        kind=spec.kind_doc,
                    )
                    produced += 1
                    if _cap_reached():
                        return
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.error(
            "source %s failed after %d docs (%s); keeping what was collected and re-raising",
            name, produced, reason,
        )
        raise  # the pipeline leaves this source pending so the next run retries it

"""Live social data connectors.

* **Bluesky.** Public AppView search API, no credentials needed.
* **Hacker News.** Algolia search API, no credentials needed.
* **Reddit.** Unauthenticated JSON is blocked (HTTP 403), so this uses the
  OAuth2 *client-credentials* flow. Set ``SP_REDDIT_CLIENT_ID`` and
  ``SP_REDDIT_CLIENT_SECRET`` (create a "script" app at
  https://www.reddit.com/prefs/apps).

Every connector returns the same normalised shape: ``{id, text, author,
created_at, url, source}``. The rest of the pipeline never needs to know
where a post came from (an adapter pattern).

The previous version returned *hard-coded fake posts* when credentials were
missing. A data product should never do that, so we now raise a clear error.
"""
from __future__ import annotations

from datetime import UTC, datetime

import httpx

from app.config import get_settings
from app.services.preprocessing import strip_html


class SourceError(RuntimeError):
    pass


TIMEOUT = httpx.Timeout(15.0)


def _client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, headers={"User-Agent": get_settings().reddit_user_agent}, follow_redirects=True)


def fetch_bluesky(query: str, limit: int, lang: str | None = "en") -> list[dict]:
    params = {"q": query, "limit": min(limit, 100), "sort": "latest"}
    if lang:
        params["lang"] = lang
    with _client() as c:
        r = c.get("https://api.bsky.app/xrpc/app.bsky.feed.searchPosts", params=params)
    if r.status_code != 200:
        raise SourceError(f"Bluesky returned HTTP {r.status_code}")
    items = []
    for p in r.json().get("posts", []):
        text = (p.get("record") or {}).get("text", "").strip()
        if len(text) < 10:
            continue
        handle = p["author"]["handle"]
        rkey = p["uri"].rsplit("/", 1)[-1]
        items.append({"id": p["cid"], "text": text, "author": handle,
                      "created_at": (p.get("record") or {}).get("createdAt") or p.get("indexedAt"),
                      "url": f"https://bsky.app/profile/{handle}/post/{rkey}", "source": "bluesky",
                      "engagement": p.get("likeCount", 0) + p.get("repostCount", 0)})
    return items


def fetch_hackernews(query: str, limit: int) -> list[dict]:
    with _client() as c:
        r = c.get("https://hn.algolia.com/api/v1/search_by_date",
                  params={"query": query, "tags": "comment", "hitsPerPage": min(limit, 100)})
    if r.status_code != 200:
        raise SourceError(f"Hacker News returned HTTP {r.status_code}")
    items = []
    for h in r.json().get("hits", []):
        text = strip_html(h.get("comment_text") or "")
        if len(text) < 10:
            continue
        items.append({"id": h["objectID"], "text": text[:2000], "author": h.get("author"),
                      "created_at": h.get("created_at"),
                      "url": f"https://news.ycombinator.com/item?id={h['objectID']}", "source": "hackernews",
                      "engagement": h.get("points") or 0})
    return items


def fetch_reddit(subreddit: str, limit: int) -> list[dict]:
    s = get_settings()
    if not (s.reddit_client_id and s.reddit_client_secret):
        raise SourceError("Reddit requires OAuth credentials: set SP_REDDIT_CLIENT_ID and SP_REDDIT_CLIENT_SECRET "
                          "in backend/.env (create a 'script' app at reddit.com/prefs/apps).")
    with _client() as c:
        tok = c.post("https://www.reddit.com/api/v1/access_token", data={"grant_type": "client_credentials"},
                     auth=(s.reddit_client_id, s.reddit_client_secret))
        if tok.status_code != 200:
            raise SourceError(f"Reddit auth failed (HTTP {tok.status_code})")
        r = c.get(f"https://oauth.reddit.com/r/{subreddit}/comments", params={"limit": min(limit, 100)},
                  headers={"Authorization": f"Bearer {tok.json()['access_token']}"})
    if r.status_code != 200:
        raise SourceError(f"Reddit returned HTTP {r.status_code}")
    items = []
    for child in r.json().get("data", {}).get("children", []):
        d = child["data"]
        body = (d.get("body") or "").strip()
        if len(body) < 10 or body in ("[deleted]", "[removed]"):
            continue
        items.append({"id": d["id"], "text": body[:2000], "author": d.get("author"),
                      "created_at": datetime.fromtimestamp(d["created_utc"], tz=UTC).isoformat(),
                      "url": f"https://reddit.com{d.get('permalink', '')}", "source": "reddit",
                      "engagement": d.get("score", 0)})
    return items


def fetch(source: str, query: str, limit: int) -> list[dict]:
    limit = min(limit, get_settings().max_source_items)
    if source == "bluesky":
        return fetch_bluesky(query, limit)
    if source == "hackernews":
        return fetch_hackernews(query, limit)
    if source == "reddit":
        return fetch_reddit(query.removeprefix("r/"), limit)
    raise SourceError(f"Unknown source {source!r}")

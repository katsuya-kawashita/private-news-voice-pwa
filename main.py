from __future__ import annotations

import base64
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import feedparser
import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "news_digest.db"

app = FastAPI(title="Private News Voice PWA", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "app" / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "app" / "templates"))
security = HTTPBasic(auto_error=False)


GENRE_KEYWORDS = {
    "economy": ["economy", "economics", "markets", "finance", "business", "earnings", "trade", "inflation"],
    "politics": ["politics", "policy", "election", "government", "congress", "parliament", "diplomacy", "white house"],
    "technology": ["technology", "ai", "artificial intelligence", "chip", "semiconductor", "software", "robot", "startup"],
}


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS digests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                digest_date TEXT NOT NULL,
                generated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


@app.on_event("startup")
def startup_event() -> None:
    init_db()


def check_auth(credentials: Optional[HTTPBasicCredentials] = Depends(security)) -> None:
    username = os.getenv("APP_USERNAME", "")
    password = os.getenv("APP_PASSWORD", "")
    if not username and not password:
        return
    if not credentials or credentials.username != username or credentials.password != password:
        raise HTTPException(status_code=401, detail="Unauthorized")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_item(item: Dict[str, Any], source: str, genre: str) -> Dict[str, Any]:
    return {
        "title": item.get("title", "(no title)"),
        "url": item.get("url") or item.get("link") or "",
        "summary": item.get("summary", ""),
        "source": source,
        "genre": genre,
        "published": item.get("published") or item.get("pubDate") or item.get("updated") or "",
    }


async def fetch_nyt() -> List[Dict[str, Any]]:
    api_key = os.getenv("NYT_API_KEY", "")
    if not api_key:
        return []

    sections = {
        "economy": "business",
        "politics": "politics",
        "technology": "technology",
    }
    results: List[Dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=20.0) as client:
        for genre, section in sections.items():
            url = f"https://api.nytimes.com/svc/topstories/v2/{section}.json"
            resp = await client.get(url, params={"api-key": api_key})
            resp.raise_for_status()
            data = resp.json()
            for item in data.get("results", [])[:4]:
                results.append(
                    normalize_item(
                        {
                            "title": item.get("title"),
                            "url": item.get("url"),
                            "summary": item.get("abstract", ""),
                            "published": item.get("published_date", ""),
                        },
                        source="The New York Times",
                        genre=genre,
                    )
                )
    return results


async def fetch_rss(feed_url: str, source: str, genre: str) -> List[Dict[str, Any]]:
    if not feed_url:
        return []
    parsed = feedparser.parse(feed_url)
    items = []
    for entry in parsed.entries[:6]:
        items.append(
            normalize_item(
                {
                    "title": getattr(entry, "title", ""),
                    "url": getattr(entry, "link", ""),
                    "summary": getattr(entry, "summary", ""),
                    "published": getattr(entry, "published", ""),
                },
                source=source,
                genre=genre,
            )
        )
    return items


async def collect_news() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    items.extend(await fetch_nyt())

    rss_sources = [
        (os.getenv("WSJ_RSS_BUSINESS", ""), "The Wall Street Journal", "economy"),
        (os.getenv("WSJ_RSS_POLITICS", ""), "The Wall Street Journal", "politics"),
        (os.getenv("WSJ_RSS_TECH", ""), "The Wall Street Journal", "technology"),
        (os.getenv("NIKKEI_RSS_BUSINESS", ""), "Nikkei", "economy"),
        (os.getenv("NIKKEI_RSS_POLITICS", ""), "Nikkei", "politics"),
        (os.getenv("NIKKEI_RSS_TECH", ""), "Nikkei", "technology"),
        (os.getenv("YOMIURI_RSS_BUSINESS", ""), "Yomiuri", "economy"),
        (os.getenv("YOMIURI_RSS_POLITICS", ""), "Yomiuri", "politics"),
        (os.getenv("YOMIURI_RSS_TECH", ""), "Yomiuri", "technology"),
    ]

    for feed_url, source, genre in rss_sources:
        try:
            items.extend(await fetch_rss(feed_url, source, genre))
        except Exception:
            continue

    seen = set()
    deduped = []
    for item in items:
        key = (item["title"].strip(), item["source"], item["genre"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def select_top_items(items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {"economy": [], "politics": [], "technology": []}
    for genre in grouped:
        genre_items = [x for x in items if x["genre"] == genre]
        grouped[genre] = genre_items[:5]
    return grouped


async def summarize_with_openai(grouped: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return heuristic_digest(grouped)

    prompt = {
        "economy": grouped["economy"],
        "politics": grouped["politics"],
        "technology": grouped["technology"],
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "gpt-5-mini",
                "input": [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "You are a calm, accurate news curator for private personal use. "
                                    "Create a Japanese morning digest with 3 sections: 経済, 政治, 先端技術. "
                                    "For each section, produce 2-3 bullet summaries grounded only in the supplied items. "
                                    "Then produce a 60-90 second spoken script in natural Japanese. "
                                    "Return strict JSON with keys sections and spoken_script."
                                ),
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": str(prompt)}],
                    },
                ],
                "text": {"format": {"type": "json_object"}},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        output_text = data["output"][0]["content"][0]["text"]
        import json
        return json.loads(output_text)


def heuristic_digest(grouped: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    sections = {}
    for key, label in [("economy", "経済"), ("politics", "政治"), ("technology", "先端技術")]:
        bullets = []
        for item in grouped[key][:3]:
            bullets.append(f"{item['source']}：{item['title']}")
        sections[label] = bullets or ["該当ニュースを取得できませんでした。"]

    spoken_script = (
        "おはようございます。今日の主要ニュースをお伝えします。"
        f"経済では、{'、'.join(sections['経済'][:2])}。"
        f"政治では、{'、'.join(sections['政治'][:2])}。"
        f"先端技術では、{'、'.join(sections['先端技術'][:2])}。"
        "以上、朝のニュースダイジェストでした。"
    )
    return {"sections": sections, "spoken_script": spoken_script}


def save_digest(payload: Dict[str, Any]) -> None:
    import json
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO digests (digest_date, generated_at, payload_json) VALUES (?, ?, ?)",
            (datetime.now().date().isoformat(), utc_now_iso(), json.dumps(payload, ensure_ascii=False)),
        )
        conn.commit()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request, _: None = Depends(check_auth)):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/digest")
async def api_digest(_: None = Depends(check_auth)):
    items = await collect_news()
    grouped = select_top_items(items)
    digest = await summarize_with_openai(grouped)
    payload = {
        "generated_at": utc_now_iso(),
        "items": grouped,
        "digest": digest,
    }
    save_digest(payload)
    return JSONResponse(payload)


@app.get("/healthz")
async def healthz():
    return {"ok": True, "time": utc_now_iso()}

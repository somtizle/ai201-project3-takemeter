from __future__ import annotations

import argparse
import csv
import html
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from bs4 import BeautifulSoup
except ImportError as exc:  # pragma: no cover - user-facing dependency message
    raise SystemExit("This collector needs beautifulsoup4. Run it with the project/reference virtualenv.") from exc

USER_AGENT = "Mozilla/5.0 TakeMeter student project"
BASE_URL = "https://old.reddit.com"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(request, timeout=30, context=context) as response:
        return response.read().decode("utf-8", errors="replace")


def clean_text(value: str) -> str:
    value = html.unescape(value or "")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def absolute_url(value: str) -> str:
    if not value:
        return ""
    if value.startswith("http"):
        return value
    return f"{BASE_URL}{value}"


def parse_comment_listing(markup: str) -> tuple[list[dict[str, str]], str]:
    soup = BeautifulSoup(markup, "html.parser")
    rows: list[dict[str, str]] = []

    for thing in soup.select("div.thing.comment"):
        thing_id = thing.get("data-fullname") or thing.get("id") or ""
        md = thing.select_one("div.entry div.md")
        if md is None:
            continue
        text = clean_text(md.get_text(" "))
        if len(text) < 8:
            continue
        link = thing.select_one("a.bylink, a[data-event-action='permalink']")
        parent = thing.find_previous("a", class_="title")
        rows.append(
            {
                "text": text,
                "source_url": absolute_url(link.get("href", "")) if link else "",
                "thread_type": "recent_comment",
                "reddit_id": thing_id,
                "created_utc": "",
                "post_title": clean_text(parent.get_text(" ")) if parent else "",
            }
        )

    next_link = soup.select_one("span.next-button a")
    return rows, (next_link.get("href", "") if next_link else "")


def parse_submission_listing(markup: str, listing: str) -> tuple[list[dict[str, str]], str]:
    soup = BeautifulSoup(markup, "html.parser")
    rows: list[dict[str, str]] = []

    for thing in soup.select("div.thing.link"):
        thing_id = thing.get("data-fullname") or thing.get("id") or ""
        title = thing.select_one("a.title")
        if title is None:
            continue
        text = clean_text(title.get_text(" "))
        if len(text) < 8:
            continue
        comments = thing.select_one("a.bylink")
        rows.append(
            {
                "text": text,
                "source_url": absolute_url(comments.get("href", "")) if comments else "",
                "thread_type": f"{listing}_submission",
                "reddit_id": thing_id,
                "created_utc": "",
                "post_title": text,
            }
        )

    next_link = soup.select_one("span.next-button a")
    return rows, (next_link.get("href", "") if next_link else "")


def collect_comments(target: int, sleep_seconds: float) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    url = f"{BASE_URL}/r/soccer/comments/"
    while url and len(rows) < target:
        page_rows, next_url = parse_comment_listing(fetch(url))
        for row in page_rows:
            key = row["reddit_id"] or row["source_url"] or row["text"]
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            if len(rows) >= target:
                break
        url = next_url
        time.sleep(sleep_seconds)
    return rows


def collect_submissions(target: int, sleep_seconds: float) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    listings = [
        "new",
        "hot",
        "top/?sort=top&t=week",
        "top/?sort=top&t=month",
        "search/?q=flair%3AOfficial&restrict_sr=on&sort=new&t=month",
        "search/?q=flair%3ATransfers&restrict_sr=on&sort=new&t=month",
        "search/?q=flair%3ANews&restrict_sr=on&sort=new&t=month",
    ]
    for listing in listings:
        url = f"{BASE_URL}/r/soccer/{listing}"
        while url and len(rows) < target:
            page_rows, next_url = parse_submission_listing(fetch(url), listing.split("/")[0])
            for row in page_rows:
                key = row["reddit_id"] or row["source_url"] or row["text"]
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
                if len(rows) >= target:
                    break
            url = next_url
            time.sleep(sleep_seconds)
        if len(rows) >= target:
            break
    return rows


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["text", "label", "notes", "source_url", "thread_type", "reddit_id", "created_utc", "post_title"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["label"] = ""
            output["notes"] = ""
            writer.writerow(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect public old Reddit r/soccer text for TakeMeter.")
    parser.add_argument("--comments", type=int, default=180)
    parser.add_argument("--submissions", type=int, default=120)
    parser.add_argument("--sleep", type=float, default=0.75)
    parser.add_argument("--output", type=Path, default=Path("data/r_soccer_raw.csv"))
    args = parser.parse_args()

    rows = collect_comments(args.comments, args.sleep)
    rows.extend(collect_submissions(args.submissions, args.sleep))
    write_rows(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()

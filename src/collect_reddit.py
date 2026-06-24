from __future__ import annotations

import argparse
import csv
import html
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

LISTINGS = ["hot", "new", "top"]
USER_AGENT = "TakeMeter student project by u/example"


def clean_text(value: str) -> str:
    value = html.unescape(value or "")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def fetch_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(request, timeout=20, context=context) as response:
        return json.load(response)


def collect_listing_posts(subreddit: str, target: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for listing in LISTINGS:
        after = ""
        while len(rows) < target:
            params = {"limit": 100}
            if listing == "top":
                params["t"] = "month"
            if after:
                params["after"] = after
            url = f"https://www.reddit.com/r/{subreddit}/{listing}.json?{urllib.parse.urlencode(params)}"
            try:
                data = fetch_json(url)
            except urllib.error.HTTPError as error:
                print(f"Reddit rejected {url}: HTTP {error.code} {error.reason}")
                return rows
            except urllib.error.URLError as error:
                print(f"Could not reach {url}: {error.reason}")
                return rows
            children = data.get("data", {}).get("children", [])
            if not children:
                break

            for child in children:
                post = child.get("data", {})
                post_id = post.get("id", "")
                if not post_id or post_id in seen:
                    continue
                seen.add(post_id)
                title = clean_text(post.get("title", ""))
                body = clean_text(post.get("selftext", ""))
                text = title if not body else f"{title} {body}"
                if len(text) < 20:
                    continue
                permalink = post.get("permalink", "")
                rows.append(
                    {
                        "text": text,
                        "source_url": f"https://www.reddit.com{permalink}",
                        "thread_type": listing,
                        "reddit_id": post_id,
                        "created_utc": str(post.get("created_utc", "")),
                        "label": "",
                        "notes": "",
                    }
                )
                if len(rows) >= target:
                    return rows

            after = data.get("data", {}).get("after") or ""
            if not after:
                break
            time.sleep(1)

    return rows


def write_rows(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["text", "label", "notes", "source_url", "thread_type", "reddit_id", "created_utc"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect public Reddit listing posts for TakeMeter annotation.")
    parser.add_argument("--subreddit", default="soccer")
    parser.add_argument("--target", type=int, default=250)
    parser.add_argument("--output", type=Path, default=Path("data/r_soccer_raw.csv"))
    args = parser.parse_args()

    rows = collect_listing_posts(args.subreddit, args.target)
    write_rows(rows, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")
    if len(rows) < args.target:
        print("Collection ended early. Reddit may have limited access from this environment.")


if __name__ == "__main__":
    main()

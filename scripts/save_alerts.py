import gzip, hashlib, json, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data/samples/nws_snapshots"
HEADERS = {"User-Agent": "weather-rag-student-project", "Accept": "application/geo+json"}


def get(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print("retry", attempt, e, file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit("failed: " + url)


def main():
    end = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - timedelta(days=7)
    stamp = end.strftime("%Y%m%dT%H%M%SZ")
    active = get("https://api.weather.gov/alerts/active?status=actual")
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    url = "https://api.weather.gov/alerts?" + urllib.parse.urlencode(
        {"status": "actual", "start": start.strftime(fmt), "end": end.strftime(fmt), "limit": 500})
    features, pages, complete = {}, 0, False
    while url:
        page = get(url)
        pages += 1
        rows = page.get("features", [])
        for f in rows:
            features[f["properties"]["id"]] = f
        nxt = (page.get("pagination") or {}).get("next")
        if not rows or not nxt or nxt == url:
            complete = True
            break
        if pages % 5 == 0:
            print(pages, len(features), rows[-1]["properties"]["sent"], flush=True)
        url = nxt
        time.sleep(0.5)
    manifest = {"fetched_at": end.strftime(fmt), "window_start": start.strftime(fmt), "pages": pages,
                "pagination_finished": complete, "files": {}}
    for name, rows in (("history", list(features.values())), ("active", active["features"])):
        path = OUT / f"nws_{name}_{stamp}.jsonl.gz"
        rows.sort(key=lambda f: (f["properties"]["sent"], f["properties"]["id"]))
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            for f in rows:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")
        manifest["files"][path.name] = {"alerts": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / f"manifest_{stamp}.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


main()

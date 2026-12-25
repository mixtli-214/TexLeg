import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

# --- Configuration ---
DOCS_DIR = Path("docs")
ARCHIVE_DIR = DOCS_DIR / "archive"
DATA_JSON = DOCS_DIR / "data.json"
DATA_CSV = DOCS_DIR / "data.csv"
ARCHIVE_INDEX = ARCHIVE_DIR / "index.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Evergreen TLO RSS feeds (TLO rolls these over automatically each session)
TLO_FEEDS = [
    ("House Filed", "Filed", "https://capitol.texas.gov/MyTLO/RSS/RSS.aspx?Type=todaysfiledhouse"),
    ("Senate Filed", "Filed", "https://capitol.texas.gov/MyTLO/RSS/RSS.aspx?Type=todaysfiledsenate"),
    ("Fiscal Notes", "Fiscal Note / Analysis", "https://capitol.texas.gov/MyTLO/RSS/RSS.aspx?Type=todaysfiscalnotes"),
    ("Bill Analyses", "Fiscal Note / Analysis", "https://capitol.texas.gov/MyTLO/RSS/RSS.aspx?Type=todaysbillanalyses"),
    ("Passed Bills", "Passed", "https://capitol.texas.gov/MyTLO/RSS/RSS.aspx?Type=todaysbillspassed"),
]

TML_INDEX_URL = "https://www.tml.org/579/Legislative-Update"
# Optional: paste the Texas Register Title 34 RSS URL here once copied from sos.texas.gov
TEXREG_RSS_URL = ""

STAGE_RANK = {
    "Filed": 1,
    "TML Highlight": 2,
    "Rulemaking": 2,
    "Fiscal Note / Analysis": 3,
    "Passed": 4,
}

# Local municipal & economic development keyword pre-filter
KEYWORDS = [
    "municipality", "municipal", "city", "cities", "town", "home-rule", "home rule",
    "general-law", "general law", "local government", "economic development",
    "type a", "type b", "chapter 380", "chapter 381", "chapter 311", "chapter 312",
    "chapter 313", "chapter 403", "jet", "tirz", "tif", "pid", "public improvement",
    "tax increment", "abatement", "sales tax", "property tax", "ad valorem",
    "appraisal", "no-new-revenue", "voter-approval", "revenue cap", "hotel occupancy",
    "zoning", "platting", "subdivision", "building permit", "impact fee", "annexation",
    "etj", "extraterritorial", "preempt", "preemption", "ordinance", "housing",
    "accessory dwelling", "adu", "commercial", "short-term rental", "infrastructure",
    "water", "wastewater", "broadband", "utility", "comptroller", "franchise fee",
    "bond", "certificate of obligation", "debt", "public finance", "downtown",
    "redevelopment", "data center", "incentive",
]

BILL_ID_RE = re.compile(r"\b(H\.?B\.?|S\.?B\.?|H\.?J\.?R\.?|S\.?J\.?R\.?)\s*(\d+)\b", re.I)
SESSION_URL_RE = re.compile(r"LegSess=(\d+[R\d])", re.I)


def get_active_session(now_utc: datetime) -> tuple[str, str]:
    """
    Auto-detect the active/upcoming Texas Legislature regular session.
    Pre-filing opens in Nov of even years for the odd-year session:
      Nov 2026 - Oct 2028 -> 90R (90th Texas Legislature, 2027)
      Nov 2028 - Oct 2030 -> 91R (91st Texas Legislature, 2029)
    """
    year = now_utc.year
    if year % 2 == 0:
        session_year = year + 1 if now_utc.month >= 11 else year - 1
    else:
        session_year = year

    session_num = ((session_year - 1845) // 2) + 1
    suffix = "th"
    if not (11 <= session_num % 100 <= 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(session_num % 10, "th")

    code = f"{session_num}R"
    label = f"{session_num}{suffix} Texas Legislature ({session_year})"
    return code, label


def normalize_bill_id(text: str) -> str | None:
    m = BILL_ID_RE.search(text or "")
    if not m:
        return None
    prefix = m.group(1).replace(".", "").upper()
    return f"{prefix} {m.group(2)}"


def extract_session_from_url(url: str, fallback_session: str) -> str:
    m = SESSION_URL_RE.search(url or "")
    return m.group(1).upper() if m else fallback_session


def passes_keyword_filter(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in KEYWORDS)


def load_existing_data() -> dict:
    if DATA_JSON.exists():
        try:
            return json.loads(DATA_JSON.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not parse existing {DATA_JSON}: {exc}")
    return {"session": "", "session_label": "", "updated_utc": "", "items": []}


def archive_previous_session(existing: dict) -> None:
    old_session = existing.get("session") or "archive"
    old_items = existing.get("items") or []
    if not old_items:
        return

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_json_path = ARCHIVE_DIR / f"{old_session}.json"
    archive_csv_path = ARCHIVE_DIR / f"{old_session}.csv"

    archive_json_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    write_csv(old_items, archive_csv_path)

    # Update archive index so the website can list past sessions automatically
    index_entries = []
    if ARCHIVE_INDEX.exists():
        try:
            index_entries = json.loads(ARCHIVE_INDEX.read_text(encoding="utf-8"))
        except Exception:
            index_entries = []

    index_entries = [e for e in index_entries if e.get("session") != old_session]
    index_entries.insert(
        0,
        {
            "session": old_session,
            "session_label": existing.get("session_label") or old_session,
            "count": len(old_items),
            "archived_utc": datetime.now(timezone.utc).isoformat(),
            "json": f"archive/{old_session}.json",
            "csv": f"archive/{old_session}.csv",
        },
    )
    ARCHIVE_INDEX.write_text(json.dumps(index_entries, indent=2), encoding="utf-8")
    print(f"[ARCHIVE] Filed away {len(old_items)} items from {old_session} -> {archive_json_path}")


def fetch_tlo_feeds(default_session: str) -> list[dict]:
    collected = []
    for feed_name, stage, url in TLO_FEEDS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            print(f"[TLO] {feed_name}: HTTP {resp.status_code}")
            if resp.status_code != 200:
                continue
            parsed = feedparser.parse(resp.content)
            print(f"[TLO] {feed_name}: {len(parsed.entries)} entries")
            for entry in parsed.entries:
                title = (entry.get("title") or "").strip()
                summary = BeautifulSoup(entry.get("summary") or "", "html.parser").get_text(" ", strip=True)
                link = (entry.get("link") or "").strip()
                bill_id = normalize_bill_id(f"{title} {summary}") or title[:40]
                item_session = extract_session_from_url(link, default_session)
                collected.append(
                    {
                        "id": bill_id,
                        "session": item_session,
                        "title": title,
                        "raw_text": f"{title}. {summary}".strip(),
                        "url": link,
                        "source": f"TLO ({feed_name})",
                        "stage": stage,
                        "published": entry.get("published") or "",
                    }
                )
        except Exception as exc:
            print(f"[WARN] TLO {feed_name} failed: {exc}")
    return collected


def fetch_tml_updates(default_session: str) -> list[dict]:
    collected = []
    try:
        resp = requests.get(TML_INDEX_URL, headers=HEADERS, timeout=20)
        print(f"[TML] Index status: HTTP {resp.status_code}")
        if resp.status_code != 200:
            return collected

        soup = BeautifulSoup(resp.text, "html.parser")
        issue_url = None
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            low = href.lower()
            if "number-" in low and not low.endswith(".pdf") and "documentcenter" not in low:
                issue_url = href if href.startswith("http") else f"https://www.tml.org{href}"
                break

        if not issue_url:
            print("[TML] No HTML Legislative Update link found on index page.")
            return collected

        print(f"[TML] Fetching newest issue: {issue_url}")
        issue_resp = requests.get(issue_url, headers=HEADERS, timeout=20)
        print(f"[TML] Issue status: HTTP {issue_resp.status_code}")
        if issue_resp.status_code != 200:
            return collected

        issue_soup = BeautifulSoup(issue_resp.text, "html.parser")
        seen_bills = set()
        for tag in issue_soup.find_all(["p", "li"]):
            text = tag.get_text(" ", strip=True)
            if len(text) < 40:
                continue
            bill_id = normalize_bill_id(text)
            if bill_id and bill_id not in seen_bills:
                seen_bills.add(bill_id)
                collected.append(
                    {
                        "id": bill_id,
                        "session": default_session,
                        "title": f"{bill_id} — TML Legislative Update",
                        "raw_text": text[:1000],
                        "url": issue_url,
                        "source": "TML Legislative Update",
                        "stage": "TML Highlight",
                        "published": "",
                    }
                )
        print(f"[TML] Extracted {len(collected)} bill mentions from newest issue")
    except Exception as exc:
        print(f"[WARN] TML fetch failed: {exc}")
    return collected


def fetch_texreg(default_session: str) -> list[dict]:
    if not TEXREG_RSS_URL:
        return []
    collected = []
    try:
        resp = requests.get(TEXREG_RSS_URL, headers=HEADERS, timeout=20)
        print(f"[TexReg] Status: HTTP {resp.status_code}")
        if resp.status_code != 200:
            return collected
        parsed = feedparser.parse(resp.content)
        print(f"[TexReg] {len(parsed.entries)} entries")
        for entry in parsed.entries:
            title = (entry.get("title") or "").strip()
            summary = BeautifulSoup(entry.get("summary") or "", "html.parser").get_text(" ", strip=True)
            link = (entry.get("link") or "").strip()
            collected.append(
                {
                    "id": title[:50],
                    "session": default_session,
                    "title": title,
                    "raw_text": f"{title}. {summary}".strip(),
                    "url": link,
                    "source": "Texas Register (Comptroller)",
                    "stage": "Rulemaking",
                    "published": entry.get("published") or "",
                }
            )
    except Exception as exc:
        print(f"[WARN] Texas Register fetch failed: {exc}")
    return collected


def classify_with_gemini(candidates: list[dict]) -> dict[str, dict]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[WARN] GEMINI_API_KEY is not set; skipping AI classification.")
        return {}

    client = genai.Client(api_key=api_key)
    results: dict[str, dict] = {}
    batch_size = 25

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        payload = [
            {
                "key": item["key"],
                "id": item["id"],
                "source": item["source"],
                "stage": item["stage"],
                "text": item["raw_text"][:700],
            }
            for item in batch
        ]

        prompt = (
            "You are a senior Texas municipal policy and economic development analyst.\n"
            "Evaluate each item for relevance to Texas cities, municipal budgets/taxes, "
            "zoning/permitting, local authority, or economic development corporations (Type A/B, TIRZ, PID, Ch. 380/381/403).\n"
            "Return a JSON array with one object per input item using these exact keys:\n"
            "- key: exact input key string\n"
            "- relevant: boolean (true only if materially relevant to Texas cities or economic development)\n"
            "- category: one of ['Municipal Finance & Tax', 'Economic Development & Incentives', "
            "'Land Use, Zoning & Housing', 'Local Authority & Preemption', 'Infrastructure & Utilities']\n"
            "- impact: one of ['Revenue Threat', 'Authority Preemption', 'New ED Tool', 'Watch']\n"
            "- affected_cities: array of 1-3 short labels from ['All Cities', 'Home-Rule Cities (5k+)', "
            "'Major Metros (250k+)', 'Mid-Size & Suburban Cities', 'Small / General-Law Cities', "
            "'EDC / TIRZ Cities', 'Specific Bracketed City'] (if a population bracket targets a specific city like Dallas, Houston, Austin, San Antonio, Fort Worth, or Waco, include that city name)\n"
            "- summary: crisp 2-sentence plain-English explanation of what the bill or rule does\n"
            "- city_impact: concrete 1-2 sentence analysis of how affected cities' budgets, planning/permitting staff, council authority, or EDC programs would change if enacted\n\n"
            f"Items:\n{json.dumps(payload, ensure_ascii=False)}"
        )

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            parsed = json.loads(response.text)
            if isinstance(parsed, list):
                for row in parsed:
                    if isinstance(row, dict) and row.get("key"):
                        results[row["key"]] = row
            print(f"[GEMINI] Batch {i // batch_size + 1}: classified {len(batch)} items")
        except Exception as exc:
            print(f"[WARN] Gemini batch {i // batch_size + 1} failed: {exc}")

    return results


def write_csv(items: list[dict], path: Path) -> None:
    fieldnames = [
        "session",
        "id",
        "stage",
        "impact",
        "category",
        "affected_cities",
        "title",
        "summary",
        "city_impact",
        "sources",
        "url",
        "first_seen_utc",
        "last_seen_utc",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            row = {k: item.get(k, "") for k in fieldnames}
            if isinstance(row["affected_cities"], list):
                row["affected_cities"] = "; ".join(row["affected_cities"])
            if isinstance(row["sources"], list):
                row["sources"] = "; ".join(row["sources"])
            writer.writerow(row)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    active_session, active_label = get_active_session(now_utc)
    print(f"[SESSION] Active session: {active_session} — {active_label}")

    existing = load_existing_data()
    if existing.get("session") and existing["session"] != active_session:
        archive_previous_session(existing)
        existing = {"session": active_session, "session_label": active_label, "items": []}

    items_by_key: dict[str, dict] = {}
    for item in existing.get("items", []):
        key = item.get("key") or f"{item.get('session', active_session)}:{item.get('id')}"
        item["key"] = key
        items_by_key[key] = item

    # Fetch daily TLO feeds
    raw_items = fetch_tlo_feeds(active_session)

    # Fetch weekly Friday sources (also run if data.json is currently empty so initial tests pull data)
    is_friday = now_utc.weekday() == 4
    if is_friday or not items_by_key:
        raw_items.extend(fetch_tml_updates(active_session))
        raw_items.extend(fetch_texreg(active_session))

    # Merge incoming items & identify candidates needing Gemini analysis
    to_classify: dict[str, dict] = {}
    for raw in raw_items:
        key = f"{raw['session']}:{raw['id']}"
        raw["key"] = key

        if key in items_by_key:
            existing_item = items_by_key[key]
            # Upgrade stage if bill moved forward (e.g., Filed -> Passed)
            if STAGE_RANK.get(raw["stage"], 0) > STAGE_RANK.get(existing_item.get("stage", ""), 0):
                existing_item["stage"] = raw["stage"]
            sources = set(existing_item.get("sources") or [])
            sources.add(raw["source"])
            existing_item["sources"] = sorted(sources)
            existing_item["last_seen_utc"] = now_iso
            if not existing_item.get("city_impact"):
                to_classify[key] = raw
        else:
            # TML Legislative Update items are already pre-vetted for Texas cities
            if raw["source"] == "TML Legislative Update" or passes_keyword_filter(raw["raw_text"]):
                to_classify[key] = raw

    print(f"[FILTER] {len(raw_items)} raw items -> {len(to_classify)} candidates for Gemini analysis")

    if to_classify:
        ai_map = classify_with_gemini(list(to_classify.values()))
        for key, raw in to_classify.items():
            ai = ai_map.get(key)
            if not ai or not ai.get("relevant", False):
                continue

            if key in items_by_key:
                items_by_key[key].update(
                    {
                        "category": ai.get("category", items_by_key[key].get("category", "Local Authority & Preemption")),
                        "impact": ai.get("impact", items_by_key[key].get("impact", "Watch")),
                        "affected_cities": ai.get("affected_cities", ["All Cities"]),
                        "summary": ai.get("summary", items_by_key[key].get("summary", "")),
                        "city_impact": ai.get("city_impact", ""),
                        "last_seen_utc": now_iso,
                    }
                )
            else:
                items_by_key[key] = {
                    "key": key,
                    "session": raw["session"],
                    "id": raw["id"],
                    "title": raw["title"],
                    "stage": raw["stage"],
                    "category": ai.get("category", "Local Authority & Preemption"),
                    "impact": ai.get("impact", "Watch"),
                    "affected_cities": ai.get("affected_cities", ["All Cities"]),
                    "summary": ai.get("summary", ""),
                    "city_impact": ai.get("city_impact", ""),
                    "sources": [raw["source"]],
                    "url": raw["url"],
                    "first_seen_utc": now_iso,
                    "last_seen_utc": now_iso,
                }

    # Sort: Passed first, then highest-priority impacts, then newest
    impact_rank = {"Revenue Threat": 1, "Authority Preemption": 2, "New ED Tool": 3, "Watch": 4}
    final_items = sorted(
        items_by_key.values(),
        key=lambda x: (
            -STAGE_RANK.get(x.get("stage", ""), 0),
            impact_rank.get(x.get("impact", ""), 9),
            x.get("last_seen_utc", ""),
        ),
    )

    output = {
        "session": active_session,
        "session_label": active_label,
        "updated_utc": now_iso,
        "items": final_items,
    }

    DATA_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    write_csv(final_items, DATA_CSV)
    print(f"[DONE] Saved {len(final_items)} tracked items for {active_session} -> {DATA_JSON}")


if __name__ == "__main__":
    main()

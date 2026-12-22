import csv, json, os, re
from datetime import datetime, timedelta, timezone
from bs4 import BeautifulSoup
import feedparser, requests
from google import genai

# --- 1. CONFIGURE YOUR PUBLIC FEEDS (no login required) ---
TLO_FEEDS = {
    "House Filed": "PASTE_90R_TODAYS_BILLS_FILED_HOUSE_RSS",
    "Senate Filed": "PASTE_90R_TODAYS_BILLS_FILED_SENATE_RSS",
    "Fiscal Notes": "PASTE_90R_TODAYS_FISCAL_NOTES_RSS",
    "Bill Analyses": "PASTE_90R_TODAYS_BILL_ANALYSES_RSS",
}
TEXREG_RSS_URL = "PASTE_CURRENT_SOS_TEXREG_RSS_URL"
TML_UPDATES_URL = "https://www.tml.org/579/Legislative-Update"

KEYWORDS = [
    "municipality", "municipal", "city", "zoning", "land use", "property tax",
    "ad valorem", "appraisal", "sales tax", "sales price", "economic development",
    "chapter 380", "tirz", "tax increment", "hotel occupancy", "project financing zone",
    "impact fee", "certificate of obligation", "data center", "housing", "utility",
    "comptroller", "accessory commercial", "local government", "preempt"
]

DATA_JSON = "docs/data.json"
DATA_CSV = "docs/data.csv"
BILL_RE = re.compile(r"\b(HB|SB|HJR|SJR)\s?(\d{1,4})\b", re.IGNORECASE)

def load_existing():
    if os.path.exists(DATA_JSON):
        with open(DATA_JSON, encoding="utf-8") as f:
            return {item["id"]: item for item in json.load(f).get("items", [])}
    return {}

def extract_bill_id(text):
    m = BILL_RE.search(text or "")
    return f"{m.group(1).upper()} {m.group(2)}" if m else None

def fetch_tlo_candidates(existing):
    candidates = {}
    for label, url in TLO_FEEDS.items():
        if "PASTE_" in url:
            continue
        for entry in feedparser.parse(url).entries:
            title = entry.get("title", "")
            summary = entry.get("summary", "")
            blob = f"{title} {summary}".lower()
            bill_id = extract_bill_id(blob) or title[:40]
            # Always re-check Fiscal Notes / Analyses; keyword-filter raw filings
            if label in ("Fiscal Notes", "Bill Analyses") or any(k in blob for k in KEYWORDS):
                if bill_id not in existing or label in ("Fiscal Notes", "Bill Analyses"):
                    candidates[bill_id] = {
                        "id": bill_id,
                        "source": f"TLO ({label})",
                        "title": title,
                        "raw_text": summary[:600],
                        "date": entry.get("published", datetime.now(timezone.utc).strftime("%Y-%m-%d")),
                        "url": entry.get("link", ""),
                    }
    return list(candidates.values())

def fetch_comptroller_rules(existing):
    if "PASTE_" in TEXREG_RSS_URL:
        return []
    new_rules = []
    for entry in feedparser.parse(TEXREG_RSS_URL).entries:
        blob = f"{entry.get('title', '')} {entry.get('summary', '')}".lower()
        if any(k in blob for k in ("comptroller", "title 34", "34 tac")):
            rule_id = f"34 TAC: {entry.get('title', '')[:45]}"
            if rule_id not in existing:
                new_rules.append({
                    "id": rule_id,
                    "source": "Texas Register (Comptroller)",
                    "title": entry.get("title", ""),
                    "raw_text": entry.get("summary", "")[:600],
                    "date": entry.get("published", datetime.now(timezone.utc).strftime("%Y-%m-%d")),
                    "url": entry.get("link", ""),
                })
    return new_rules

def fetch_tml_safety_net(existing):
    """Friday safety valve: grabs bill numbers from the latest TML update missed by TLO."""
    try:
        r = requests.get(TML_UPDATES_URL, timeout=20)
        soup = BeautifulSoup(r.text, "html.parser")
        # Find the newest update link on TML's archive page
        latest_link = next(
            (a["href"] for a in soup.find_all("a", href=True) if "Number-" in a["href"]),
            None,
        )
        if not latest_link:
            return []
        if latest_link.startswith("/"):
            latest_link = f"https://www.tml.org{latest_link}"
        page = requests.get(latest_link, timeout=20).text
        found_bills = {f"{m[0].upper()} {m[1]}" for m in BILL_RE.findall(page)}
        missed = []
        for bill_id in sorted(found_bills):
            if bill_id not in existing:
                code = bill_id.replace(" ", "")
                missed.append({
                    "id": bill_id,
                    "source": "TML Safety Net",
                    "title": f"{bill_id} (Flagged in TML Legislative Update)",
                    "raw_text": f"Mentioned in latest TML update: {latest_link}",
                    "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "url": f"https://capitol.texas.gov/BillLookup/History.aspx?LegSess=90R&Bill={code}",
                })
        return missed
    except Exception as e:
        print(f"TML safety net skipped: {e}")
        return []

def ai_classify(items):
    if not items:
        return []
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""
    You are a Texas municipal government and economic development policy analyst.
    Evaluate each item below. Keep ONLY items materially relevant to Texas cities
    or economic development (tax base, appraisals, sales tax, Ch. 380/TIRZ/PFZ/HOT,
    zoning/land use, impact fees, utilities, data centers, local preemption, or
    Comptroller rulemaking). Always keep items from "Texas Register (Comptroller)"
    or "TML Safety Net".

    Return a JSON array of objects with exact keys:
    id, relevant (boolean), category (one of: "Tax Base & Appraisals", "ED Tools & Incentives",
    "Zoning & Land Use", "Infrastructure & Data Centers", "Comptroller Rulemaking", "Local Control"),
    impact (one of: "Revenue Threat", "Authority Preemption", "New ED Tool", "Watch"),
    summary (2 concise plain-English sentences for a city manager or EDO director).

    Items: {json.dumps(items)}
    """
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    results = {x["id"]: x for x in json.loads(resp.text)}
    enriched = []
    for item in items:
        ai = results.get(item["id"])
        if ai and ai.get("relevant"):
            enriched.append({
                "id": item["id"],
                "source": item["source"],
                "title": item["title"],
                "category": ai.get("category", "Local Control"),
                "impact": ai.get("impact", "Watch"),
                "summary": ai.get("summary", ""),
                "date": item["date"],
                "url": item["url"],
            })
    return enriched

def main():
    os.makedirs("docs", exist_ok=True)
    existing = load_existing()
    ct_now = datetime.now(timezone(timedelta(hours=-6)))

    candidates = fetch_tlo_candidates(existing)
    # Run Friday safety valves on Fridays (or whenever manually triggered)
    if ct_now.weekday() == 4 or os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        candidates += fetch_comptroller_rules(existing)
        candidates += fetch_tml_safety_net(existing)

    for item in ai_classify(candidates):
        existing[item["id"]] = item

    ordered = sorted(existing.values(), key=lambda x: x.get("date", ""), reverse=True)
    with open(DATA_JSON, "w", encoding="utf-8") as f:
        json.dump({"updated_utc": datetime.now(timezone.utc).isoformat(), "items": ordered}, f, indent=2)

    fields = ["id", "source", "category", "impact", "title", "summary", "date", "url"]
    with open(DATA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(ordered)

if __name__ == "__main__":
    main()

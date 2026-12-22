"""The selected news articles for the GILD knowledge graph (Kite Pharma / Yescarta, 2017-2018).

Topic: Gilead's acquisition of Kite Pharma and Kite's CAR-T
cell therapy Yescarta (axicabtagene ciloleucel) - the deal, its regulatory
clearance, the FDA and EU approvals, clinical-trial data (ZUMA-1, ZUMA-3) and
the follow-on partnerships and acquisitions, August 2017 - December 2018.

Article text: news.csv has headlines
only, and the news site of the selected items (Benzinga) blocks automated
access (Cloudflare "you have been blocked"), so it was not fetched. Instead,
where the news item reports a Gilead/Kite press release, that release is
fetched from gilead.com (robots.txt allows it) as the item's supporting text.
Items without a release (analyst and competitor pieces) keep their headline as
text. The news.csv headline stays the FinancialNews entity in every case.

Each article also carries the real market impact of its GILD company-day
(IIS and CAR from the shared dataset).

Outputs
    kg/selected_articles.csv   the 20 articles: ids, headline, dates, URL, publisher,
                               IIS/CAR, press-release URL, fetch status (committed; no body text)
    kg/articles/<id>.txt       body text (git-ignored, local only; publishers' copyright)
    kg/articles/raw/<id>.html  fetched pages (git-ignored cache; never re-fetched)

Usage:
    python kg/build_articles.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import KG_DIR  # noqa: E402
from common.data import load_events, load_headline_corpus  # noqa: E402

PR = "https://www.gilead.com/news/news-details/"
# article_id, headline_id in the corpus (common/data.py), press release path or None, role in the story
ARTICLES = [
    ("A01", 24063, "2017/gilead-sciences-to-acquire-kite-pharma-for-119-billion", "deal announced"),
    ("A02", 24059, None, "second report of the deal (strategy angle)"),
    ("A03", 24056, None, "competitor reaction (Juno Therapeutics)"),
    ("A04", 24130, None, "analyst upgrade after the deal"),
    ("A05", 24356, "2017/gilead-sciences-and-kite-pharma-announce-expiration-of-hart-scott-rodino-waiting-period",
     "antitrust clearance (HSR)"),
    ("A06", 24608, "2017/kites-yescarta-axicabtagene-ciloleucel-becomes-first-car-t-therapy-approved-by-the-fda-for-"
                   "the-treatment-of-adult-patients-with-relapsed-or-refractory-large-b-cell-lymphoma-after-two-or-more",
     "FDA approval of Yescarta"),
    ("A07", 24620, None, "analyst reaction to the FDA approval"),
    ("A08", 25332, "2017/gilead-sciences-and-kite-to-acquire-cell-design-labs", "acquisition of Cell Design Labs"),
    ("A09", 25355, "2017/kite-announces-long-term-data-from-pivotal-zuma-1-study-of-yescarta-axicabtagene-ciloleucel-in-"
                   "patients-with-refractory-large-b-cell-lymphoma", "ZUMA-1 long-term data"),
    ("A10", 25994, "2018/kite-announces-clinical-collaboration-to-evaluate-investigational-combination-of-yescarta-"
                   "axicabtagene-ciloleucel-and-pfizers-utomilumab-in-large-b-cell-lymphoma", "Pfizer collaboration"),
    ("A11", 26588, "2018/kite-a-gilead-company-and-sangamo-therapeutics-announce-collaboration-to-develop-next-"
                   "generation-engineered-cell-therapies-for-the-treatment-of-cancer", "Sangamo collaboration"),
    ("A12", 27481, None, "facility acquisition from Astellas"),
    ("A13", 28010, "2018/kite-announces-new-worldwide-facilities-and-expanded-collaboration-with-national-cancer-"
                   "institute-to-support-cell-therapy-pipeline", "new facilities, NCI collaboration"),
    ("A14", 28352, "2018/kite-announces-new-data-analyses-for-car-t-therapy-in-patients-with-blood-cancers-at-the-2018-"
                   "american-society-of-clinical-oncology-meeting", "ZUMA-1 analyses at ASCO 2018"),
    ("A15", 28901, "2018/european-chmp-adopts-positive-opinion-for-yescarta-axicabtagene-ciloleucel-for-the-treatment-of-"
                   "relapsed-or-refractory-dlbcl-and-pmbcl-after-two-or-more-lines-of-systemic-therapy",
     "EU CHMP positive opinion (Yescarta and Novartis' Kymriah)"),
    ("A16", 29319, "2018/kite-and-gadeta-announce-strategic-collaboration-to-advance-gamma-delta-t-cell-receptor-"
                   "technology-for-solid-tumors", "Gadeta collaboration"),
    ("A17", 30210, "2018/yescarta-axicabtagene-ciloleucel-receives-european-marketing-authorization-for-the-treatment-of-"
                   "relapsed-or-refractory-dlbcl-and-pmbcl-after-two-or-more-lines-of-systemic-therapy",
     "EU marketing authorization"),
    ("A18", 30957, "2018/kite-and-hifibio-therapeutics-announce-a-research-collaboration-to-develop-technology-for-the-"
                   "potential-discovery-of-neoantigen-reactive-t-cell-receptors-tcrs-for-the-treatment-of-cancer",
     "HiFiBiO collaboration"),
    ("A19", 32165, "2018/kite-announces-two-year-data-for-yescarta-axicabtagene-ciloleucel-in-patients-with-refractory-"
                   "large-b-cell-lymphoma", "ZUMA-1 two-year data"),
    ("A20", 32227, "2018/kite-announces-updated-data-from-zuma-3-study-of-kte-x19-in-adult-patients-with-relapsed-or-"
                   "refractory-acute-lymphoblastic-leukemia", "ZUMA-3 (KTE-X19) data"),
]
ARTICLE_DIR = KG_DIR / "articles"
USER_AGENT = "Mozilla/5.0 (compatible; research fetcher)"
STOP_MARKERS = ("Forward-Looking Statement", "Important Safety Information", "About Gilead Sciences",
                "U.S. Important Safety", "Important U.S. Safety")


def extract_release(html):
    """Press-release body from a gilead.com page: paragraphs of <main>, cut before the boilerplate."""
    soup = BeautifulSoup(html, "lxml")
    main = soup.select_one("main") or soup
    paras = []
    for p in main.find_all("p"):
        t = " ".join(p.get_text(" ", strip=True).split())
        if any(t.startswith(m) or t.lower().startswith(m.lower()) for m in STOP_MARKERS):
            break
        if len(t) >= 40:
            paras.append(t)
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    return title, "\n\n".join(paras)


def fetch(article_id, path):
    raw = ARTICLE_DIR / "raw" / f"{article_id}.html"
    if raw.exists():
        return 200, raw.read_text(encoding="utf-8"), True
    r = requests.get(PR + path, headers={"User-Agent": USER_AGENT}, timeout=30)
    if r.status_code == 200:
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(r.text, encoding="utf-8")
    time.sleep(2)  # polite: one request every 2 s
    return r.status_code, r.text, False


def main():
    corpus = load_headline_corpus().set_index("headline_id")
    events = load_events().set_index("sample_id")
    ARTICLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for aid, hid, path, role in ARTICLES:
        h = corpus.loc[hid]
        ev = events.loc[f"GILD_{h['event_date'].replace('-', '')}"]
        row = {"article_id": aid, "headline_id": hid, "pub_date": h["pub_date"], "event_date": h["event_date"],
               "symbol": h["symbol"], "headline": h["headline"], "publisher": h["publisher"], "url": h["URL"],
               "role": role, "IIS": int(ev["IIS"]), "CAR": round(float(ev["CAR"]), 5), "split": ev["split"],
               "press_release_url": PR + path if path else "", "text_source": "headline only", "fetch_status": "",
               "release_title": "", "body_chars": 0}
        body, cached = "", False
        if path:
            status, html, cached = fetch(aid, path)
            row["fetch_status"] = str(status)  # HTTP status of the original fetch (re-runs read the cached page)
            if status == 200:
                row["release_title"], body = extract_release(html)
                row["text_source"] = "gilead.com press release" if body else "headline only (empty page)"
        text = f"{h['headline']}\n\n{body}" if body else h["headline"]
        (ARTICLE_DIR / f"{aid}.txt").write_text(text, encoding="utf-8")
        row["body_chars"] = len(body)
        rows.append(row)
        shown = f"{row['fetch_status']}{' (cached)' if path and cached else ''}"
        print(f"{aid} {h['pub_date']} IIS {row['IIS']:+d}  {row['text_source']:<26} {shown:<12} "
              f"{len(body):>6} chars  {h['headline'][:70]}")
    df = pd.DataFrame(rows)
    df.to_csv(KG_DIR / "selected_articles.csv", index=False)
    print(f"\n{len(df)} articles; with press-release text: {(df['text_source'] == 'gilead.com press release').sum()}; "
          f"headline only: {(df['text_source'] != 'gilead.com press release').sum()}")


if __name__ == "__main__":
    main()

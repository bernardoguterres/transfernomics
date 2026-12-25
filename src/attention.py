"""How much was each big transfer talked about? Wikipedia page views as a worldwide attention measure.

For a set of candidate transfers (the five largest fees of every season from 2015/16, when Wikipedia's
page-view statistics begin, plus the most prominent free or low-fee moves), this script downloads the
daily page views of the player's Wikipedia article in eight language editions (English, Spanish,
French, German, Italian, Portuguese, Arabic, Turkish) from the Wikimedia REST API and writes them to
data/external/wiki_pageviews.csv.gz. The analysis (notebook 12) turns them into an attention score.

Articles are found through Wikidata: the English article title below is resolved to its Wikidata item,
whose site links give the title in each language. Titles were checked by hand.

Usage:  python src/attention.py      (needs internet; about forty minutes)
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "wiki_pageviews.csv.gz"
CACHE = ROOT / "data" / "external" / "pageviews_cache"  # one file per player, so a broken run can resume
LANGS = ["en", "es", "fr", "de", "it", "pt", "ar", "tr"]
START, END = "20150701", "20260630"
HEADERS = {"User-Agent": "transfer-network-coursework/1.0 (academic research script)"}

# English Wikipedia titles of the players in the candidate set (checked by hand)
TITLES = {
    "Kevin De Bruyne": "Kevin De Bruyne", "Raheem Sterling": "Raheem Sterling", "Ángel Di María": "Ángel Di María",
    "Anthony Martial": "Anthony Martial", "Alex Teixeira": "Alex Teixeira", "Paul Pogba": "Paul Pogba",
    "Hulk": "Hulk (footballer)", "John Stones": "John Stones", "Leroy Sané": "Leroy Sané",
    "Granit Xhaka": "Granit Xhaka", "Neymar": "Neymar", "Ousmane Dembélé": "Ousmane Dembélé",
    "Philippe Coutinho": "Philippe Coutinho", "Romelu Lukaku": "Romelu Lukaku", "Virgil van Dijk": "Virgil van Dijk",
    "Kylian Mbappé": "Kylian Mbappé", "Cristiano Ronaldo": "Cristiano Ronaldo",
    "Kepa Arrizabalaga": "Kepa Arrizabalaga", "Alisson": "Alisson Becker", "Thomas Lemar": "Thomas Lemar",
    "João Félix": "João Félix", "Antoine Griezmann": "Antoine Griezmann", "Harry Maguire": "Harry Maguire",
    "Frenkie de Jong": "Frenkie de Jong", "Matthijs de Ligt": "Matthijs de Ligt", "Kai Havertz": "Kai Havertz",
    "Arthur Melo": "Arthur (footballer, born 1996)", "Victor Osimhen": "Victor Osimhen", "Rúben Dias": "Rúben Dias",
    "Miralem Pjanić": "Miralem Pjanić", "Jack Grealish": "Jack Grealish", "Dušan Vlahović": "Dušan Vlahović",
    "Jadon Sancho": "Jadon Sancho", "Achraf Hakimi": "Achraf Hakimi", "Enzo Fernández": "Enzo Fernández",
    "Antony": "Antony (footballer, born 2000)", "Darwin Núñez": "Darwin Núñez", "Wesley Fofana": "Wesley Fofana",
    "Aurélien Tchouaméni": "Aurélien Tchouaméni", "Jude Bellingham": "Jude Bellingham", "Declan Rice": "Declan Rice",
    "Moisés Caicedo": "Moisés Caicedo", "Harry Kane": "Harry Kane", "Randal Kolo Muani": "Randal Kolo Muani",
    "Khvicha Kvaratskhelia": "Khvicha Kvaratskhelia", "Jhon Durán": "Jhon Durán", "Omar Marmoush": "Omar Marmoush",
    "Julián Alvarez": "Julián Alvarez", "João Neves": "João Neves", "Alexander Isak": "Alexander Isak",
    "Florian Wirtz": "Florian Wirtz", "Hugo Ekitiké": "Hugo Ekitike", "Benjamin Sesko": "Benjamin Šeško",
    "Bryan Mbeumo": "Bryan Mbeumo", "Lionel Messi": "Lionel Messi", "Karim Benzema": "Karim Benzema",
    "Sergio Ramos": "Sergio Ramos", "Eden Hazard": "Eden Hazard", "Gonzalo Higuaín": "Gonzalo Higuaín",
    "Oscar": "Oscar (footballer, born 1991)",
}


def get(url: str) -> dict:
    """GET with a pause between calls and long back-off on 429, as Wikimedia's rate limits ask."""
    for attempt in range(8):
        time.sleep(4.0)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {}
            time.sleep(60 * (attempt + 1) if e.code == 429 else 2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def sitelinks(en_title: str) -> dict[str, str]:
    q = get("https://en.wikipedia.org/w/api.php?action=query&prop=pageprops&redirects=1&format=json&titles="
            + urllib.parse.quote(en_title))
    page = next(iter(q["query"]["pages"].values()))
    qid = page["pageprops"]["wikibase_item"]
    e = get(f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json")["entities"][qid]["sitelinks"]
    return {lang: e[f"{lang}wiki"]["title"] for lang in LANGS if f"{lang}wiki" in e} | {"qid": qid}


def links_key(player: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in player)


def views(lang: str, title: str) -> pd.Series:
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    j = get(f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{lang}.wikipedia/all-access/user/"
            f"{t}/daily/{START}/{END}")
    items = j.get("items", [])
    return pd.Series({pd.Timestamp(i["timestamp"][:8]): i["views"] for i in items}, dtype=float)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for player, en in TITLES.items():
        f = CACHE / f"{links_key(player)}.csv"
        if not f.exists():
            links = sitelinks(en)
            part = [pd.DataFrame({"player": player, "qid": links["qid"], "lang": lang, "title": links[lang],
                                  "date": (s := views(lang, links[lang])).index, "views": s.values})
                    for lang in LANGS if lang in links]
            pd.concat(part, ignore_index=True).to_csv(f, index=False)
            print(player, links["qid"], len(part), "languages", flush=True)
        rows.append(pd.read_csv(f))
    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out.date, format="mixed").dt.strftime("%Y-%m-%d")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out):,} rows to {OUT}")

#!/usr/bin/env python3
"""
divflow_prices.py - aktuelle Kurse fuer DivFlow, stuendlich. Nur Kurs, Waehrung und Zeitpunkt, sonst nichts.
Laeuft in der GitHub Action (Yahoo sperrt den Webhoster) und schreibt divflow_prices.json.gz.
Eigene Titel (Secret DIVFLOW_SYMBOLS_URL, divflow_extra.txt) kommen zuerst dran. Drosselt Yahoo, bleiben die alten Kurse stehen.
Es wird immer das ganze Universum ausgegeben, damit das oeffentliche Repo nicht verraet, was im Depot liegt.
"""
from __future__ import annotations
import argparse, gzip, json, logging, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import yfinance as yf

import divflow_signals as ds

log = logging.getLogger("divflow_prices")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "divflow_prices.json.gz")
stop = {"at": 0.0, "limit": False}


def one(t: str):
    if stop["limit"] or time.time() >= stop["at"]:
        return t, None
    try:
        k = yf.Ticker(t)
        h = k.history(period="1d", auto_adjust=False)
        m = k.history_metadata or {}
        p = m.get("regularMarketPrice") or (float(h["Close"].iloc[-1]) if len(h) else None)
        ts = m.get("regularMarketTime")
        if hasattr(ts, "timestamp"):
            ts = ts.timestamp()
        if not p or not ts:
            return t, None
        return t, [round(float(p), 5), m.get("currency") or "", int(ts)]
    except Exception as e:
        x = f"{type(e).__name__} {e}".lower()
        if "ratelimit" in x or "rate limit" in x or "too many" in x or "429" in x:
            if not stop["limit"]:
                log.warning("Yahoo drosselt bei %s, Rest behaelt die alten Kurse", t)
            stop["limit"] = True
        return t, None


def load_old(url: str) -> dict:
    try:
        raw = urllib.request.urlopen(url, timeout=30).read() if url else open(OUT, "rb").read()
        return json.loads(gzip.decompress(raw)).get("prices", {})
    except Exception as e:
        log.info("keine alten Kurse: %s", e)
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--old", default="", help="Adresse der vorigen Datei")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    own = set(ds.remote_symbols())
    extra = os.path.join(HERE, "divflow_extra.txt")
    if os.path.exists(extra):
        own |= {x.strip() for x in open(extra, encoding="utf-8") if x.strip() and not x.startswith("#")}
    old = load_old(a.old)
    tickers = sorted(ds.universe(), key=lambda t: (t not in own, (old.get(t) or [0, "", 0])[2], t))
    stop["at"] = time.time() + a.minutes * 60
    out = {t: old[t] for t in tickers if t in old}
    n = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for t, r in ex.map(one, tickers):
            if r:
                out[t] = r
                n += 1
    if not n:
        raise SystemExit("Kein einziger Kurs geladen, Datei bleibt unveraendert.")
    with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump({"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "count": len(out), "fresh": n, "prices": dict(sorted(out.items()))}, f, ensure_ascii=False, separators=(",", ":"))
    log.info("%d Kurse neu, %d gesamt, %.0f KB", n, len(out), os.path.getsize(OUT) / 1024)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
divflow_events.py - Dividenden-Historie, naechste Ex-/Zahltage und Quartalszahlen-Termine fuer DivFlow.
Laeuft in der GitHub Action (Yahoo sperrt den Webhoster) und schreibt divflow_events.json.gz.
DivFlow importiert die Datei (cron/events_import.php oder zusammen mit dem Signal-Import).
Universum = wie divflow_signals.py (ticker_meta.json + divflow_extra.txt).
Drosselt Yahoo, wartet das Skript. Was trotzdem fehlt, bleibt aus dem vorigen Lauf erhalten.
"""
from __future__ import annotations
import argparse, gzip, json, logging, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import pandas as pd
import yfinance as yf

import divflow_signals as ds

log = logging.getLogger("divflow_events")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "divflow_events.json.gz")
YEARS = 6
PAUSE = 0.35      # Sekunden Abstand je Titel und Thread, Yahoo drosselt sonst


def _d(v) -> str | None:
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        if isinstance(v, (datetime, pd.Timestamp)):
            return v.strftime("%Y-%m-%d")
        if isinstance(v, date):
            return v.isoformat()
        return str(v)[:10]
    except Exception:
        return None


def _num(v):
    try:
        f = float(v)
        return None if pd.isna(f) else round(f, 4)
    except Exception:
        return None


class Limited(Exception):
    """Yahoo drosselt (HTTP 429)."""


def _is_limit(e: Exception) -> bool:
    x = f"{type(e).__name__} {e}".lower()
    return "ratelimit" in x or "rate limit" in x or "too many requests" in x or "429" in x


def _get(fn, default):
    """Teilabfrage: Drosselung weiterreichen, andere Fehler schlucken."""
    try:
        return fn() or default
    except Exception as e:
        if _is_limit(e):
            raise Limited(str(e))
        return default


def fetch(t: str) -> dict | None:
    tk = yf.Ticker(t)
    try:
        divs = tk.dividends
    except Exception as e:
        if _is_limit(e):
            raise Limited(str(e))
        return None
    today = date.today().isoformat()
    rec: dict = {"d": [], "nx": None, "np": None, "ne": [], "ee": None, "re": None, "cur": None, "at": today}
    rec["cur"] = _get(lambda: tk.history_metadata, {}).get("currency")
    if divs is not None and len(divs):
        cut = pd.Timestamp.now(tz=divs.index.tz) - pd.DateOffset(years=YEARS)
        rec["d"] = [[_d(i), round(float(v), 5)] for i, v in divs[divs.index >= cut].items() if float(v) > 0]
    cal = _get(lambda: tk.calendar, {})
    nx, npay = _d(cal.get("Ex-Dividend Date")), _d(cal.get("Dividend Date"))
    rec["nx"] = nx if nx and nx >= today else None
    rec["np"] = npay if npay and npay >= today else None
    ed = cal.get("Earnings Date")
    if ed is not None:
        ed = ed if isinstance(ed, (list, tuple)) else [ed]
        rec["ne"] = sorted({x for x in (_d(e) for e in ed) if x})[:2]
    rec["ee"], rec["re"] = _num(cal.get("Earnings Average")), _num(cal.get("Revenue Average"))
    inf = _get(lambda: tk.info, {})        # Gewinn je Aktie und Dividendenabdeckung
    for k, src in (("eps", "trailingEps"), ("epf", "forwardEps"), ("dps", "dividendRate"), ("pay", "payoutRatio"), ("fcf", "freeCashflow"), ("sh", "sharesOutstanding")):
        v = _num(inf.get(src))
        if v is not None:
            rec[k] = v
    cc = (inf.get("currency") or "").strip()
    if cc:
        rec["ccy"] = cc
    w = (inf.get("website") or "").strip().lower()
    if w:
        w = w.split("://")[-1].split("/")[0]
        rec["web"] = w[4:] if w.startswith("www.") else w
    if "dps" not in rec:
        v = _num(inf.get("trailingAnnualDividendRate"))
        if v:
            rec["dps"] = v
    return rec


_lock = threading.Lock()
_state = {"until": 0.0, "hits": 0, "stop": 0.0}


def one(t: str) -> tuple[str, dict | None]:
    """Ein Titel. Bei Drosselung warten alle gemeinsam (60, 120, 180 ... Sekunden), nach Ablauf des Zeitbudgets wird uebersprungen."""
    for attempt in range(4):
        while True:
            if time.time() >= _state["stop"]:
                return t, None
            w = _state["until"] - time.time()
            if w <= 0:
                break
            time.sleep(min(w, 5))
        try:
            rec = fetch(t)
            time.sleep(PAUSE)
            return t, rec
        except Limited:
            with _lock:
                if time.time() >= _state["until"]:
                    _state["hits"] += 1
                    w = min(60 * _state["hits"], 300)
                    _state["until"] = time.time() + w
                    log.warning("Yahoo drosselt bei %s, Pause %d s", t, w)
        except Exception as e:
            log.debug("%s: %s", t, e)
            return t, None
    return t, None


def load_old() -> dict:
    try:
        with gzip.open(OUT, "rt", encoding="utf-8") as f:
            return json.load(f).get("tickers", {})
    except Exception:
        return {}


def order(tickers: list[str], old: dict) -> list[str]:
    """Eigene Titel zuerst, dann die mit den aeltesten Daten. So kommt auch bei Drosselung jeder regelmaessig dran."""
    own = set(ds.remote_symbols())
    extra = os.path.join(HERE, "divflow_extra.txt")
    if os.path.exists(extra):
        own |= {ln.strip() for ln in open(extra, encoding="utf-8") if ln.strip() and not ln.startswith("#")}
    return sorted(tickers, key=lambda t: (t not in own, (old.get(t) or {}).get("at", ""), t in old, t))


def merge(rec: dict | None, prev: dict | None) -> dict | None:
    """Nichts Neues bekommen: alte Daten behalten, abgelaufene Termine entfernen."""
    if rec is not None:
        if not rec["d"] and prev and prev.get("d"):
            rec["d"] = prev["d"]
        return rec
    if not prev:
        return None
    today = date.today().isoformat()
    out = dict(prev)
    for k in ("nx", "np"):
        if out.get(k) and out[k] < today:
            out[k] = None
    out["ne"] = [x for x in out.get("ne") or [] if x >= today]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=45, help="Zeitbudget, danach bleiben alte Daten stehen")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    tickers = ds.universe()
    if a.limit:
        tickers = tickers[:a.limit]
    old = load_old()
    tickers = order(tickers, old)
    _state["stop"] = time.time() + a.minutes * 60
    log.info("%d Ticker, %d davon schon im Bestand", len(tickers), sum(t in old for t in tickers))
    out, bad, kept = {}, [], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for k, (t, rec) in enumerate(ex.map(one, tickers), 1):
            fresh = rec is not None
            rec = merge(rec, old.get(t))
            if rec is None:
                bad.append(t)
            else:
                out[t] = rec
                kept += not fresh
            if k % 100 == 0:
                log.info("%d/%d", k, len(tickers))
    payload = {"updated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "count": len(out), "kept": kept, "no_data": sorted(bad), "tickers": out}
    with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    nd = sum(1 for r in out.values() if r["d"]); ne = sum(1 for r in out.values() if r["ne"]); nn = sum(1 for r in out.values() if r["np"])
    log.info("%d Ticker, davon %d mit Dividenden, %d mit Zahlen-Termin, %d mit Zahltag; %d aus frueherem Lauf, %d ohne Daten -> %s (%.1f MB)", len(out), nd, ne, nn, kept, len(bad), OUT, os.path.getsize(OUT) / 1e6)


if __name__ == "__main__":
    main()

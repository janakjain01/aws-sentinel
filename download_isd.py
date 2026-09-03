"""Download real Indian weather station data from NOAA (ISD-Lite).

    python download_isd.py

Safe to re-run: already-downloaded files are skipped, so if it stops halfway
just run it again.
"""
import csv, os, sys, time, urllib.request, urllib.error

YEAR    = 2023
WANT    = 100                      # how many stations to try for
OUTDIR  = os.path.join("isd", str(YEAR))
HIST    = "isd-history.csv"
BASE    = "https://www.ncei.noaa.gov/pub/data/noaa"
UA      = {"User-Agent": "aws-sentinel/1.0 (student project)"}


def fetch(url, path, tries=3):
    """Download to a temp name, then rename. A half-finished file is never
    left behind with the real name, so re-running always resumes cleanly."""
    tmp = path + ".part"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            os.replace(tmp, path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False                    # station has no data that year
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def indian_stations(year):
    """Stations in India whose record actually covers the year we want."""
    lo, hi = f"{year}0101", f"{year}1231"
    out = []
    with open(HIST, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("CTRY", "").strip() != "IN":
                continue
            begin, end = r.get("BEGIN", "").strip(), r.get("END", "").strip()
            if not (begin and end) or begin > hi or end < lo:
                continue                        # record does not overlap the year
            try:
                float(r["LAT"]); float(r["LON"]); float(r["ELEV(M)"])
            except (ValueError, KeyError, TypeError):
                continue                        # no position -> no neighbour test
            out.append((r["USAF"].strip(), r["WBAN"].strip(),
                        " ".join(r["STATION NAME"].split()), begin))
    out.sort(key=lambda s: s[3])                # longest-running first
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)

    if not os.path.exists(HIST):
        print("Station list download kar raha hoon (~4 MB)...")
        if not fetch(f"{BASE}/isd-history.csv", HIST):
            sys.exit("station list download nahi hui - internet check karo")
    print(f"station list ready: {os.path.getsize(HIST)/1e6:.1f} MB")

    stations = indian_stations(YEAR)
    print(f"{len(stations)} Indian stations {YEAR} ko cover karte hain\n")
    if not stations:
        sys.exit("koi station nahi mila - YEAR badal ke dekho")

    ok = skipped = failed = 0
    for i, (usaf, wban, name, _) in enumerate(stations[:WANT], 1):
        fn = f"{usaf}-{wban}-{YEAR}.gz"
        path = os.path.join(OUTDIR, fn)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            ok += 1
            continue
        if fetch(f"{BASE}/isd-lite/{YEAR}/{fn}", path):
            ok += 1
            print(f"  [{i:>3}/{min(WANT,len(stations))}] ok    {name[:38]}")
        else:
            skipped += 1
            print(f"  [{i:>3}/{min(WANT,len(stations))}] skip  {name[:38]}  (no data)")

    print(f"\n{ok} files ready in {OUTDIR}   ({skipped} stations ka data nahi tha)")
    if ok < 20:
        print("\n! 20 se kam stations hain. Neighbour test ko paas-paas ke stations")
        print("  chahiye. WANT badha do ya doosra YEAR try karo.")
    else:
        print("\nAgla step:")
        print(f"  python scripts/ingest_isd.py --history {HIST} --dir {OUTDIR} --year {YEAR}")
        print( "  python scripts/screen_real.py")


if __name__ == "__main__":
    main()

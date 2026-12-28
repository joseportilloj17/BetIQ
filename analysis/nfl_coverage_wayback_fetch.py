import requests, time, os, sys
TS = """20251004135411 20251014103409 20251022162138 20251022210653 20251117151432 20251122215314 20251126181126 20251126181205
20260117185723 20260129093749 20260223224248 20260304113623 20260317144225 20260407002011 20260407070839 20260618052025
20260710130637 20260712181959 20260720124102 20260721051920 20260725053524 20260810064618 20260825025828 20260829015121
20260923045558 20261002012509 20261002021318 20261002091306 20261002143353 20261103041852 20261103104743 20261105114746
20261108210445 20261109211923 20261112065113 20261206211024 20261212045552 20261213230217""".split()
raw = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
UA = {"User-Agent": "Mozilla/5.0 (research; point-in-time backtest)"}
# priority: in-season captures first (2025 Oct–Jan, 2026 Sep–Dec)
TS.sort(key=lambda t: (0 if (t[:6] >= "202509" or t[:6] <= "202601") else 1, t))
for ts in TS:
    fp = f"{raw}/{ts}.html"
    if os.path.exists(fp) and os.path.getsize(fp) > 20000:
        continue
    for att in range(6):
        try:
            r = requests.get(f"https://web.archive.org/web/{ts}id_/https://www.sharpfootballanalysis.com/stats-nfl/nfl-coverage-schemes/", headers=UA, timeout=90)
            if r.status_code == 200 and len(r.text) > 20000:
                open(fp, "w").write(r.text); print(ts, "ok", flush=True); break
            print(ts, "status", r.status_code, flush=True)
        except Exception as e:
            print(ts, "err", str(e)[:50], flush=True)
        time.sleep(30 * (att + 1))
    time.sleep(8)
print("DONE", len(os.listdir(raw)), flush=True)

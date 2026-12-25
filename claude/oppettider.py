"""Histogram over when the tournament questions open (UTC hour and weekday). No LLM cost."""
import os, time, collections, requests
import gemensamt  # loads .env
H = {"Authorization": "Token " + os.environ["METACULUS_TOKEN"]}
hours = collections.Counter(); days = collections.Counter(); n = 0
for slug in ("fall-futureeval-2026", "minibench"):
    off = 0
    while True:
        r = requests.get("https://www.metaculus.com/api/posts/", headers=H, timeout=40,
                         params={"tournaments": slug, "limit": 100, "offset": off, "order_by": "-open_time"})
        if r.status_code != 200:
            print("status", r.status_code, slug); break
        res = r.json().get("results", [])
        for p in res:
            t = p.get("open_time") or (p.get("question") or {}).get("open_time")
            if not t: continue
            from datetime import datetime
            x = datetime.fromisoformat(t.replace("Z", "+00:00"))
            hours[(slug[:4], x.hour)] += 1; days[(slug[:4], x.strftime("%a"))] += 1; n += 1
        if len(res) < 100: break
        off += 100; time.sleep(3)
    time.sleep(3)
print("n", n)
for k in sorted(hours): print(k, hours[k])
for k in sorted(days): print(k, days[k])

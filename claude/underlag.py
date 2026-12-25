"""Underlag utan modellanrop (kostar ingenting).
  Prognosmarknader:  python claude/underlag.py marknader "sökord 1" "sökord 2"
  Räknad fördelning: python claude/underlag.py raknare '<spec som JSON>' [nedre övre]
Spec-formatet står i marknad.py (SPEC_PROMPT): kind, series[{source,symbol,label,is_proxy}], window_start,
target_date, intraday, threshold, threshold_direction."""
import sys, json
import gemensamt
if len(sys.argv) < 3:
    print(__doc__); sys.exit(1)
if sys.argv[1] == "marknader":
    import prognosmarknader as pm
    rows = pm._search_all(sys.argv[2:5])
    print(f"{len(rows)} kandidater")
    for i, c in enumerate(rows):
        print(f"{i+1}. {pm._line(c)} {c['url']}")
elif sys.argv[1] == "raknare":
    import marknad
    spec = json.loads(sys.argv[2])
    for s in spec.get("series", []):
        s.setdefault("label", str(s.get("symbol")))
    bounds = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) >= 5 else None
    print(marknad._compute(spec, bounds) or "Räknaren gav inget (passar inte eller föll utanför frågans spann).")

"""Gemensamt för Claude-prognosmakarens verktyg. Nyckeln läses ur ../.env och skrivs aldrig ut."""
import json, os, sys, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import dotenv
dotenv.load_dotenv(os.path.join(ROOT, ".env"))
import logging
logging.basicConfig(level=logging.ERROR)
DONE = os.path.join(HERE, "gjorda.json")
LOG = os.path.join(HERE, "logg.tsv")

def load_done() -> dict:
    try:
        return json.load(open(DONE, encoding="utf-8"))
    except Exception:
        return {}

def done_posts() -> set:
    """(post_id, question_id eller None) för varje prognosfil i claude/prognoser. Filerna är bokföringen
    när verktygen körs i GitHub Actions, där gjorda.json inte finns kvar mellan körningarna."""
    import glob
    out = set()
    for f in glob.glob(os.path.join(HERE, "prognoser", "*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
            out.add((int(d["post_id"]), d.get("question_id")))
        except Exception:
            pass
    return out

def save_done(d: dict) -> None:
    tmp = DONE + ".tmp"
    json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, DONE)

def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

def tournaments() -> list:
    from forecasting_tools import MetaculusClient
    ids = [os.getenv("AIB_TOURNAMENT_ID") or MetaculusClient.CURRENT_AI_COMPETITION_ID, os.getenv("MINIBENCH_TOURNAMENT_ID") or MetaculusClient.CURRENT_MINIBENCH_ID]
    ids += [x.strip() for x in os.getenv("AIB_EXTRA_TOURNAMENTS", "spring-futureeval-2027").split(",") if x.strip()]
    seen, out = set(), []
    for t in ids:
        if str(t) not in seen:
            seen.add(str(t)); out.append(t)
    return out

"""Lägger en prognos och en kommentar på Metaculus ur en JSON-fil och bokför den.
Kör: uv run --locked --python 3.12 python claude/posta.py prognos.json [--torr]
Filen: {"post_id": 123, "kommentar": "resonemang på engelska",
        "sannolikhet": 0.37                                  (ja/nej)
        "alternativ": {"Namn A": 0.6, "Namn B": 0.4}          (flerval, exakta namn)
        "percentiler": {"5": 1.2, "10": 1.5, "20": ..., "40": ..., "60": ..., "80": ..., "90": ..., "95": ...}  (siffer)}"""
import sys, json, datetime
from gemensamt import load_done, save_done, now, LOG
from forecasting_tools import MetaculusClient, BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, NumericDistribution, Percentile
torr = "--torr" in sys.argv
data = json.load(open(sys.argv[1], encoding="utf-8"))
client = MetaculusClient()
q = client.get_question_by_post_id(int(data["post_id"]))
if isinstance(q, list):
    wanted = data.get("question_id")
    q = next((x for x in q if x.id_of_question == wanted), None)
    if q is None:
        sys.exit("FEL: frågan är en grupp; ange question_id för delfrågan.")
if q.close_time and q.close_time <= datetime.datetime.now(q.close_time.tzinfo):
    sys.exit(f"FEL: frågan stängde {q.close_time}; ingen prognos lagd.")
comment = (data.get("kommentar") or "").strip()
if len(comment) < 200:
    sys.exit("FEL: kommentaren ska återge resonemanget (minst 200 tecken); priset kräver det.")
summary = None
if isinstance(q, BinaryQuestion):
    p = float(data["sannolikhet"])
    if not 0 <= p <= 1:
        sys.exit("FEL: sannolikhet ska ligga mellan 0 och 1.")
    p = min(max(p, 0.01), 0.99); summary = f"{p:.3f}"
    if not torr:
        client.post_binary_question_prediction(q.id_of_question, p)
elif isinstance(q, MultipleChoiceQuestion):
    opts = data["alternativ"]
    if set(opts) != set(q.options):
        sys.exit(f"FEL: alternativen ska vara exakt {list(q.options)}")
    vals = {k: max(float(v), 0.005) for k, v in opts.items()}
    tot = sum(vals.values()); vals = {k: v / tot for k, v in vals.items()}
    summary = "; ".join(f"{k}={v:.3f}" for k, v in vals.items())
    if not torr:
        client.post_multiple_choice_question_prediction(q.id_of_question, vals)
elif isinstance(q, NumericQuestion):
    pc = sorted((float(k) / 100, float(v)) for k, v in data["percentiler"].items())
    if len(pc) < 6 or any(b[1] < a[1] for a, b in zip(pc, pc[1:])):
        sys.exit("FEL: ge minst sex percentiler med stigande värden.")
    dist = NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pc], q)
    cdf = [x.percentile for x in dist.get_cdf()]
    summary = "percentiler " + ", ".join(f"{int(p*100)}%={v:g}" for p, v in pc)
    if not torr:
        client.post_numeric_question_prediction(q.id_of_question, cdf)
else:
    sys.exit(f"FEL: frågetypen {type(q).__name__} stöds inte.")
if torr:
    print("TORRKÖRNING, inget lagt:", type(q).__name__, summary); sys.exit(0)
client.post_question_comment(q.id_of_post, comment)
done = load_done()
done[str(q.id_of_question)] = {"post_id": q.id_of_post, "tid": now(), "typ": type(q).__name__, "prognos": summary, "url": q.page_url}
save_done(done)
with open(LOG, "a", encoding="utf-8") as f:
    f.write("\t".join([now(), str(q.id_of_post), str(q.id_of_question), type(q).__name__, summary, q.question_text[:90].replace("\t", " ")]) + "\n")
print("LAGD:", q.page_url, type(q).__name__, summary)

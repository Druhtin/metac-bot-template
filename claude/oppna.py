"""Listar öppna frågor som Claude-prognosmakaren inte har besvarat än. Skriver JSON till stdout.
Kör: uv run --locked --python 3.12 python claude/oppna.py [--alla]   (--alla tar med redan besvarade)"""
import sys, json, time, datetime
from gemensamt import load_done, done_posts, tournaments
from forecasting_tools import MetaculusClient, BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
alla = "--alla" in sys.argv
done = load_done(); posts = done_posts(); client = MetaculusClient(); out = []; fel = []
for t in tournaments():
    try:
        qs = client.get_all_open_questions_from_tournament(t)
    except Exception as e:
        fel.append(f"{t}: {type(e).__name__}"); continue
    for q in qs:
        key = str(q.id_of_question)
        filed = (q.id_of_post, None) in posts or (q.id_of_post, q.id_of_question) in posts
        if (key in done or filed) and not alla:
            continue
        d = {"turnering": str(t), "post_id": q.id_of_post, "question_id": q.id_of_question, "url": q.page_url,
             "typ": type(q).__name__, "fraga": q.question_text, "bakgrund": q.background_info,
             "kriterier": q.resolution_criteria, "finstilt": q.fine_print,
             "oppnade": str(q.open_time), "stanger": str(q.close_time), "avgors": str(q.scheduled_resolution_time),
             "vikt": getattr(q, "question_weight", None)}
        if q.close_time:
            d["minuter_kvar"] = int((q.close_time - datetime.datetime.now(q.close_time.tzinfo)).total_seconds() // 60)
        if isinstance(q, MultipleChoiceQuestion):
            d["alternativ"] = list(q.options)
        if isinstance(q, NumericQuestion):
            d.update({"nedre_grans": q.lower_bound, "ovre_grans": q.upper_bound, "oppen_nedat": q.open_lower_bound,
                      "oppen_uppat": q.open_upper_bound, "enhet": q.unit_of_measure, "nollpunkt": getattr(q, "zero_point", None),
                      "delfraga": getattr(q, "group_question_option", None), "cdf_storlek": getattr(q, "cdf_size", None)})
        out.append(d)
    time.sleep(2)
out.sort(key=lambda d: d.get("minuter_kvar", 10**9))
print(json.dumps({"antal": len(out), "fel": fel, "fragor": out}, ensure_ascii=False, indent=1, default=str))

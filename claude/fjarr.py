"""Entry point for the agent_tools workflow. Reads AGENT_CMD and AGENT_ARGS (a JSON list) from the
environment and runs one of the free tools, printing the result between two markers in the log."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
cmd = os.environ.get("AGENT_CMD", "list")
try:
    args = json.loads(os.environ.get("AGENT_ARGS") or "[]")
    assert isinstance(args, list) and all(isinstance(a, (str, int, float)) for a in args) and len(args) <= 6
except Exception:
    sys.exit("AGENT_ARGS must be a JSON list of at most six strings or numbers.")
args = [str(a)[:2000] for a in args]
if cmd == "list":
    call = ["oppna.py"] + (["--alla"] if args[:1] == ["--alla"] else [])
elif cmd == "markets":
    call = ["underlag.py", "marknader"] + args[:3]
elif cmd == "baseline":
    call = ["underlag.py", "raknare"] + args[:3]
else:
    sys.exit("Unknown AGENT_CMD.")
def run():
    return subprocess.run([sys.executable, os.path.join(HERE, call[0])] + call[1:], capture_output=True, text=True, timeout=280)
r = run()
if r.returncode != 0 and cmd != "list":  # data sources time out now and then from the runners; one more try
    import time; time.sleep(8); r = run()
print("AGENT-OUT-START")
print(r.stdout[-60000:])
if r.returncode != 0:
    print("TOOL FAILED:", r.stderr[-1500:])
print("AGENT-OUT-END")
# A failed tool is reported in the output above, not as a failed job: the caller reads the text, and a
# failed job only produces a notification e-mail to the repository owner.
sys.exit(0)

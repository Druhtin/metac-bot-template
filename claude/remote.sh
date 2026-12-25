#!/usr/bin/env bash
# Run one of the agent tools on GitHub Actions and print its output.
#   claude/remote.sh list
#   claude/remote.sh markets '["bitcoin price january","btc above 100k"]'
#   claude/remote.sh baseline '["{\"kind\":\"level\",\"series\":[{\"source\":\"treasury\",\"symbol\":\"10 Yr\"}],\"target_date\":\"2027-01-08\"}"]'
# Uses REST only (gh api). Takes about a minute.
set -u
REPO="${AGENT_REPO:-Druhtin/metac-bot-template}"
WF="agent_tools.yaml"
CMD="${1:-list}"; ARGS="${2:-[]}"
before=$(gh api "repos/$REPO/actions/workflows/$WF/runs?per_page=1" -q '.workflow_runs[0].id // 0' 2>/dev/null || echo 0)
gh api -X POST "repos/$REPO/actions/workflows/$WF/dispatches" -f ref=main -f "inputs[cmd]=$CMD" -f "inputs[args]=$ARGS" >/dev/null || { echo "DISPATCH FAILED"; exit 2; }
id=""
for i in $(seq 1 20); do
  sleep 3
  id=$(gh api "repos/$REPO/actions/workflows/$WF/runs?per_page=1" -q '.workflow_runs[0].id // 0' 2>/dev/null || echo 0)
  [ "$id" != "$before" ] && [ "$id" != "0" ] && break
  id=""
done
[ -z "$id" ] && { echo "RUN NOT FOUND"; exit 2; }
for i in $(seq 1 80); do
  st=$(gh api "repos/$REPO/actions/runs/$id" -q '.status' 2>/dev/null || echo "?")
  [ "$st" = "completed" ] && break
  sleep 5
done
job=$(gh api "repos/$REPO/actions/runs/$id/jobs" -q '.jobs[0].id')
gh api "repos/$REPO/actions/jobs/$job/logs" 2>/dev/null | sed -E 's/^[0-9T:.\-]+Z //' | sed -n '/^AGENT-OUT-START/,/^AGENT-OUT-END/p' | sed '1d;$d'
echo "[run $id: $(gh api "repos/$REPO/actions/runs/$id" -q '.conclusion')]"

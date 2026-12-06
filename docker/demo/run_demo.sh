#!/usr/bin/env bash
# Headless GoC-MPC replication demo (OSRR). Writes plots/HTML/JSON to $DEMO_OUT (/out).
#   1. upstream examples/pointmass_example.py, made non-interactive (pointmass_headless.py)
#   2. 2-agent / 3-cube block stacking, static setting      (cf. paper Table I, Drake analogue)
#   3. 2-agent / 3-cube block stacking with a disturbance   (cf. paper Table III / Fig. 4)
#   4. 2-agent / 5-cube block stacking (scalability)        (cf. paper Table IV, row (5,2))
# Env: DEMO_TRIALS (default 10), DEMO_SCAL_TRIALS (default 5), DEMO_SKIP_SCAL=1 to skip 4.
set -uo pipefail
export DEMO_OUT=${DEMO_OUT:-/out}
mkdir -p "$DEMO_OUT"
D=/src/goc-mpc/docker/demo
T=${DEMO_TRIALS:-10}
TS=${DEMO_SCAL_TRIALS:-5}
fail=0

echo "[demo] host load: $(cat /proc/loadavg)"
python3 $D/pointmass_headless.py 2>&1 | grep -v "^violation:" | tee "$DEMO_OUT/pointmass.log" | grep -E "^\[pointmass\]|Error"
grep -q "\[pointmass\] RESULT: PASS" "$DEMO_OUT/pointmass.log" || fail=1

run_stack () {  # name, extra args
  local name=$1; shift
  python3 $D/block_stacking.py --name "$name" "$@" > "$DEMO_OUT/$name.log" 2>&1
  grep -E "^\[$name\]|^  \[trial|Traceback|Error" "$DEMO_OUT/$name.log" | head -60
  grep -q "\[$name\] SUMMARY" "$DEMO_OUT/$name.log" || fail=1
}
run_stack stack3_static  --cubes 3 --agents 2 --trials "$T"
run_stack stack3_disturb --cubes 3 --agents 2 --trials "$T" --disturb
if [ "${DEMO_SKIP_SCAL:-0}" != "1" ]; then
  run_stack stack5_static --cubes 5 --agents 2 --trials "$TS" --max-cycles 1200
fi

python3 - <<'EOF'
import json, glob, os
out = os.environ["DEMO_OUT"]
print("[demo] scenario            success  max_time(s)      avg_time(s)      length(m)      backtracks")
allok = True
for f in sorted(glob.glob(os.path.join(out, "stack*_results.json"))):
    s = json.load(open(f))["summary"]
    print(f"[demo] {s['name']:<18} {s['success']:>7}  {s['max_time'][0]:.3f}+-{s['max_time'][1]:.3f}  "
          f"{s['avg_time'][0]:.3f}+-{s['avg_time'][1]:.3f}  {s['length'][0]:.2f}+-{s['length'][1]:.2f}  {s['backtracks']}")
    n, d = map(int, s["success"].split("/"))
    allok &= (n >= 0.8 * d)
open(os.path.join(out, "stack_ok"), "w").write("1" if allok else "0")
EOF
[ "$(cat "$DEMO_OUT/stack_ok" 2>/dev/null)" = "1" ] || fail=1
echo "[demo] host load: $(cat /proc/loadavg)"
if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
exit $fail

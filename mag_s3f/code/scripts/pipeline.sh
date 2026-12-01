#!/usr/bin/env bash
# MAG-S3f pipeline driver: physics (I4, I6, I7), tests, smoke check, the 25 cells, the analysis.
#
#   bash scripts/pipeline.sh smoke        OUT_PARENT           tests, physics and the smoke check on bird 9511 with
#                                                              topology; output deleted
#   bash scripts/pipeline.sh blind        OUT_PARENT [HOURS]   the 25 cells on birds 9451-9452 and the analysis;
#                                                              technical facts only, output deleted; exit code 1
#                                                              unless the run is valid and well formed
#   bash scripts/pipeline.sh confirmatory OUT_PARENT [HOURS]   the run on birds 501-700 and the analysis; keeps all
#
# WORKERS sets the number of processes (default: every processor). The run works for at most HOURS per call (default
# 1) and the call exits with code 3 when it pauses; rerun the same command to go on. A step is done once it exited
# with code 0 and is not redone. In confirmatory mode the driver prints exit codes and the number of records only:
# the report of the analysis goes to analyze.log and results.json and is read after the run.
# Exit code 0: done, 1: failure, 3: paused.
set -u
KIND="$1"; PARENT="$(mkdir -p "$2" && cd "$2" && pwd)"; MAXH="${3:-1.0}"
WORKERS="${WORKERS:-$(nproc)}"
CODE="$(cd "$(dirname "$0")/.." && pwd)"
case "$KIND" in
  smoke)        OUT="$PARENT/smoke_9511"; SEEDS=() ;;
  blind)        OUT="$PARENT/blind_9451_9452"; SEEDS=(--seeds 9451-9452) ;;
  confirmatory) OUT="$PARENT/confirmatory_s3f"; SEEDS=() ;;
  *) echo "first argument: smoke, blind or confirmatory"; exit 2 ;;
esac
mkdir -p "$OUT"
cd "$CODE"
if [ "$KIND" != "confirmatory" ]; then
  # the check output goes on every exit except a pause, which keeps it for the rerun
  trap 'rc=$?; if [ $rc -ne 3 ]; then rm -rf "$OUT"; echo "check output deleted (exit $rc)"; fi' EXIT
fi
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
step() {   # $1 = name, rest = command; the step is done once it exited with code 0
  local name="$1"; shift
  [ -e "$OUT/.done_$name" ] && return 0
  "$@" >> "$OUT/$name.log" 2>&1
  local rc=$?
  log "$name exit $rc"
  if [ $rc -eq 3 ]; then log "$name paused at the time limit; rerun the same command"; exit 3; fi
  if [ $rc -ne 0 ]; then tail -5 "$OUT/$name.log"; exit 1; fi
  touch "$OUT/.done_$name"
}
log "$KIND run in $OUT with $WORKERS workers ($(nproc) processors)"
step physics python3 -I mag_s3f.py physics --out "$OUT/physics"
if [ "$KIND" = "smoke" ]; then
  step tests python3 -I test_s3f.py
  step smoke python3 -I mag_s3f.py smoke --out "$OUT/smoke"
  grep -h "tests passed" "$OUT/tests.log"
  python3 -I - "$OUT/smoke" <<'EOF'
import glob, json, sys
meta = json.load(open(sorted(glob.glob(sys.argv[1] + "/meta_smoke_*.json"))[-1]))
print("smoke issues:", meta["issues"] or "none")
print("BLAS:", [(x.get("version"), x.get("architecture")) for x in (meta.get("blas") or [])])
EOF
  log "done"
  exit 0
fi
step run python3 -I mag_s3f.py run --out "$OUT/run" --workers "$WORKERS" --max-hours "$MAXH" "${SEEDS[@]}"
log "records $(find "$OUT/run" -name 'seed_*.json' | wc -l)"
step analyze python3 -I analyze_s3f.py "$OUT/run" "${SEEDS[@]}"

if [ "$KIND" = "blind" ]; then
  python3 -I - "$OUT/run" <<'EOF' || { log "blind check: the run is not valid or not well formed"; exit 1; }
import glob, json, os, statistics, sys
run = sys.argv[1]
r = json.load(open(os.path.join(run, "results.json")))
need = ("valid", "input_issues", "invariants", "gate", "expectations", "hypotheses", "supporting", "exploratory",
        "multiplicity", "analysis_sha256", "code")
ok = {"met", "not met", "untestable"}
print("result keys present:", all(k in r for k in need))
print("valid:", r["valid"], " input issues:", r["n_input_issues"], r["input_issues"][:5])
print("invariants:", {k: v["verdict"] for k, v in r["invariants"].items()}, " I3 by", r["invariants"]["I3"].get("how"))
print("expectations well formed:", sorted(r["expectations"]), all(v.get("verdict") in ok for v in r["expectations"].values()))
print("hypotheses well formed:", sorted(r["hypotheses"]), all(v.get("verdict") in ok for v in r["hypotheses"].values()))
print("supporting:", sorted(r["supporting"]), " exploratory:", sorted(r["exploratory"]))
sec = {}
for p in glob.glob(os.path.join(run, "*", "seed_*.json")):
    rec = json.load(open(p))
    sec.setdefault(rec["cell"], []).append(rec["seconds"])
print("seconds per record:", {c: round(statistics.mean(v), 1) for c, v in sorted(sec.items())})
print("estimate for the 200 birds of the run:", round(sum(statistics.mean(v) for v in sec.values()) * 200 / 3600, 1),
      "processor hours without waiting")
fine = (r["valid"] and all(v["verdict"] == "ok" for v in r["invariants"].values())
        and all(v.get("verdict") in ok for v in list(r["expectations"].values()) + list(r["hypotheses"].values()))
        and all(k in r for k in need) and sum(len(v) for v in sec.values()) == 50)
sys.exit(0 if fine else 1)
EOF
fi
log "done"

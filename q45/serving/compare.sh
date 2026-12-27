#!/usr/bin/env bash
# Run only against an idle test pair with Q45_SERVING=bench.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source q45/profile.sh
[[ $Q45_SERVING == bench ]] || { echo 'Use the bench profile.' >&2; exit 1; }
url="http://$API_HOST:$PORT"
mkdir -p build
out=$(mktemp -d build/q45-serving.XXXXXXXX)
echo "Results in $out"
guards() {
    grep -q memguard "/proc/$(cat logs/q45-guard.pid)/cmdline"
    ssh -n "$WORKER" "cd '$PWD' && grep -q memguard /proc/\$(cat logs/q45-guard.pid)/cmdline"
}
run() {
    guards
    echo "$suite $*"
    python3 q45/serving/bench.py "$url" "$@" >>"$out/$suite.jsonl"
}
suite=off
run 0 code edit tool
suite=ab
run 0 warm
for m in 0 1 9 9 1 0; do run "$m" quick; done
run 0 edit
for m in 4 4 0; do run "$m" editquick; done
for m in 0 8 8 0; do run "$m" tool; done
run 0 warm
run 0 mixedA
run 9 mixedB
for m in 0 4 0; do run "$m" rewrite; done
run 9 code edit tool
run 13 code edit tool
for m in 1 4 8 9 13; do
    guards
    Q45_BENCH_MASK=$m python3 q45/replay/answers.py "$url"
done
for m in 9 13; do
    guards
    Q45_BENCH_MASK=$m python3 vision/check_api.py "$url" 524288
done
suite=confirm
run 0 warm
for m in 9 0 1 1 0 9; do run "$m" quick; done
run 9 mixedC
run 0 mixedD
run 0 edit
for m in 13 13 0; do run "$m" editquick; done
run 13 rewrite
suite=pair
for m in 0 4 4 0; do run "$m" rewrite; done
for m in 0 8 0 0 8; do run "$m" tool; done
for m in 9 0; do run "$m" code; done
guards
python3 q45/serving/report.py "$out"/{off,ab,confirm,pair}.jsonl >"$out/results.csv"
python3 q45/serving/check.py "$out/results.csv"

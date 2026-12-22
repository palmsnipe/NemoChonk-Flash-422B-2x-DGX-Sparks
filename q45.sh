#!/usr/bin/env bash
# Manage the sharded Q45 pair from the head, independently of the P25 containers.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source q45/profile.sh
if [[ -n ${Q45_DEPLOYMENT:-} ]]; then
    [[ -z ${Q45_FORWARDED:-} ]] || { echo 'Nested Q45 deployments are unsupported.' >&2; exit 1; }
    export Q45_FORWARDED=1
    target=$Q45_DEPLOYMENT
    # Let the target resolve its own engine, including pre-v0.3 launchers.
    unset Q45_DEPLOYMENT ENGINE
    exec "$target/q45.sh" "$@"
fi
exec 9>q45.lock
flock -n 9
remote() { ssh -o BatchMode=yes -n "$WORKER" "cd '$PWD' && $1"; }
worker() { remote "ENGINE=q45 Q45_ROOT='$Q45_ROOT' Q45_CACHE_MIB=$Q45_CACHE_MIB Q45_CHUNK=$Q45_CHUNK bash q45/rank.sh 1 $1"; }
health() { curl --noproxy '*' --max-time 5 -fsS "http://$API_HOST:$PORT/health"; }
pair_stop() {
    bash q45/rank.sh 0 stop & localpid=$!
    worker stop & remotepid=$!
    rc=0; wait "$localpid" || rc=1; wait "$remotepid" || rc=1; return "$rc"
}
case "${1:-status}" in
    status) health; echo ;;
    stop) pair_stop ;;
    check|start)
        mkdir -p logs
        remote 'mkdir -p logs'
        files=(local.sh config.sh memguard.sh q45/{rank,serve,profile}.sh runtime/q45.sha256)
        [[ "$(sha256sum "${files[@]}")" == "$(remote "sha256sum ${files[*]}")" ]] || { echo 'Deployment mismatch. Sync both ranks first.'; exit 1; }
        bash q45/rank.sh 0 check
        worker check
        [[ $1 == start ]] || exit 0
        echo "Q45 / 4 x 1048576 / $Q45_CACHE_MIB MiB projections / $Q45_CHUNK prefill chunk"
        cleanup() {
            docker logs --tail 16 nemo-sharded-q45-rank0 2>&1 || :
            remote 'docker logs --tail 16 nemo-sharded-q45-rank1 2>&1' || :
            pair_stop
        }
        trap cleanup EXIT
        bash q45/rank.sh 0 run
        worker run
        for i in {1..180}; do
            [[ $(docker inspect -f '{{.State.Running}}' nemo-sharded-q45-rank0) == true ]]
            [[ $(remote "docker inspect -f '{{.State.Running}}' nemo-sharded-q45-rank1") == true ]]
            if info=$(health 2>/dev/null) && python3 tools/health.py --context 1048576 <<<"$info"; then
                trap - EXIT; exit 0
            fi
            sleep 4
        done
        echo 'Q45 warmup timed out' >&2; exit 1 ;;
    *) echo 'Usage: ./q45.sh check|start|status|stop' >&2; exit 2 ;;
esac

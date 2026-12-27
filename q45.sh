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
worker() {
    # A previous worker checkout may reject the new replay mode even on stop.
    local replay=$Q45_REPLAY pipe_mode=$Q45_PIPELINE reuse=$Q45_LAYER_REUSE
    if [[ $1 == stop ]]; then replay=0; pipe_mode=0; reuse=0; fi
    remote "ENGINE=q45 Q45_PIPELINE=$pipe_mode Q45_LAYER_REUSE=$reuse Q45_SERVING=$Q45_SERVING Q45_ROOT='$Q45_ROOT' Q45_CACHE_MIB=$Q45_CACHE_MIB Q45_CHUNK=$Q45_CHUNK Q45_PERSIST=$Q45_PERSIST Q45_IDLE=$Q45_IDLE Q45_DYNAMIC=$Q45_DYNAMIC Q45_LONG_MODE=$Q45_LONG_MODE Q45_TRIAL=$Q45_TRIAL Q45_REPLAY=$replay bash q45/rank.sh 1 $1"
}
health() { curl --noproxy '*' --max-time 5 -fsS "http://$API_HOST:$PORT/health"; }
unit=nemo-q45-vision-$(printf '%s' "$PWD" | sha256sum | cut -c1-12)
pair_stop() {
    if systemctl --user is-active -q "$unit" 2>/dev/null; then
        systemctl --user stop "$unit"
    fi
    bash q45/rank.sh 0 stop & localpid=$!
    worker stop & remotepid=$!
    rc=0; wait "$localpid" || rc=1; wait "$remotepid" || rc=1; return "$rc"
}
case "${1:-status}" in
    status) health; echo ;;
    stop)
        head=nemo-sharded-q45-rank0
        if [[ $(docker inspect -f '{{.State.Running}}/{{index .Config.Labels "nemochonk.persist"}}/{{index .Config.Labels "nemochonk.recipe"}}' "$head" 2>/dev/null || :) == "true/1/$PWD" ]]; then
            # Seal admissions under the scheduler mutex before tearing down either rank.
            # A busy engine or failed flush leaves both ranks and gateway available.
            bash q45/checkpoint.sh checkpoint
        fi
        pair_stop ;;
    resume) bash q45/checkpoint.sh resume ;;
    check|start)
        mkdir -p logs
        remote 'mkdir -p logs'
        built_vision=0
        if grep -q '  runtime/pixtral$' runtime/q45.sha256; then built_vision=1; fi
        [[ ${Q45_VISION:-0} == "$built_vision" ]] || {
            echo 'Q45_VISION differs from the compiled runtime. Rerun preparation.' >&2; exit 1;
        }
        if [[ ${Q45_VISION:-0} == 1 ]]; then
            /usr/bin/python3 -c 'from PIL import Image, ImageOps; assert Image.Resampling.BOX'
            systemctl --user show-environment >/dev/null
            [[ -z "$(ss -ltnH "sport = :$PORT")" ]]
        fi
        files=(local.sh config.sh memguard.sh q45/{rank,serve,profile}.sh runtime/q45.sha256)
        [[ "$(sha256sum "${files[@]}")" == "$(remote "sha256sum ${files[*]}")" ]] || { echo 'Deployment mismatch. Sync both ranks first.'; exit 1; }
        bash q45/rank.sh 0 check
        worker check
        [[ $1 == start ]] || exit 0
        echo "Q45 / $PARALLEL x $CONTEXT / $Q45_CACHE_MIB MiB projections / $Q45_CHUNK prefill chunk / idle=$Q45_IDLE dynamic=$Q45_DYNAMIC long=$Q45_LONG_MODE trial=$Q45_TRIAL replay=$Q45_REPLAY"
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
            if [[ ${Q45_VISION:-0} == 1 ]]; then
                if ! curl -fsS --max-time 3 http://127.0.0.1:18888/health 2>/dev/null | python3 tools/health.py --context "$CONTEXT" --slots "$PARALLEL" >/dev/null 2>&1; then
                    sleep 4
                    continue
                fi
                if ! systemctl --user is-active -q "$unit"; then
                    systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
                      -p TimeoutStopSec=10 -p UMask=0077 -p MemoryMax=1400M \
                      /usr/bin/python3 -u vision/gateway.py "$API_HOST" "$PORT" "$WORKER" "$PARALLEL"
                    for attempt in {1..60}; do
                        if curl -sf --max-time 2 "http://$API_HOST:$PORT/vision/status" | grep -q '"healthy": true'; then break; fi
                        systemctl --user is-active -q "$unit" || { journalctl --user -u "$unit" -n 12 --no-pager; exit 1; }
                        sleep 1
                    done
                fi
            fi
            if info=$(health 2>/dev/null) && python3 tools/health.py --context "$CONTEXT" --slots "$PARALLEL" <<<"$info"; then
                trap - EXIT; exit 0
            fi
            sleep 4
        done
        echo 'Q45 warmup timed out' >&2; exit 1 ;;
    *) echo 'Usage: ./q45.sh check|start|status|stop|resume' >&2; exit 2 ;;
esac

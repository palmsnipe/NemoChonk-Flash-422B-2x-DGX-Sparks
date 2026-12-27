# Sharded Q45. Inherit fabric, container, model paths and both guards from P25.
source ./config.sh
[[ $ENGINE == q45 && $KV_SHARD == 1 && $PREFILL_STAGE == 1 ]] || {
    echo "Q45 requires PROFILE=max-context in local.sh" >&2; return 1;
}
# Pre-v0.3 sharded checkouts use an external prepared tree.
if [[ -f runtime/q45.sha256 && ! -f runtime/ENGINE && ! -d engine/q45 ]]; then
    Q45_ROOT=${Q45_ROOT:-"$HOME/mistral-5-flash-nemochonk-422b-2x-spark"}
fi
Q45_ROOT=${Q45_ROOT:-"$PWD/engine/q45"}
Q45_PIN=46f0bfc70d5faff733b2060b7492214d9a886881

# config.sh resolves both values and validates the projection cache.
Q45_CACHE_MIB=$PROJECTION_CACHE_MIB
Q45_CHUNK=$PREFILL_CHUNK
if [[ ! $Q45_ROOT =~ ^/[a-zA-Z0-9_./-]+$ || ! $Q45_CHUNK =~ ^(6144|7168|8192|12256)$ ]]; then
    echo 'Invalid Q45 input directory or prefill chunk' >&2
    return 1
fi

# Only the eight-slot 512K layout supports the tuning options below.
# config.sh already requires vision and 2048 MiB of projections for eight slots.
q45_eight_512k=0
if [[ $PARALLEL == 8 && $CONTEXT == 524288 ]]; then q45_eight_512k=1; fi
Q45_PERSIST=${Q45_PERSIST:-0}
Q45_IDLE=${Q45_IDLE:-$Q45_PERSIST}
Q45_DYNAMIC=${Q45_DYNAMIC:-0}
if [[ ! $Q45_PERSIST =~ ^[01]$ || ! $Q45_IDLE =~ ^[01]$ || ! $Q45_DYNAMIC =~ ^[01]$ ]]; then
    echo 'Q45_PERSIST, Q45_IDLE and Q45_DYNAMIC must be 0 or 1' >&2
    return 1
fi
if [[ $q45_eight_512k == 0 && ( $Q45_IDLE == 1 || $Q45_DYNAMIC == 1 || $Q45_CHUNK == 7168 ) ]]; then
    echo 'Idle banks, dynamic drafts and 7168-token chunks require eight 512K slots' >&2
    return 1
fi
if [[ $Q45_PERSIST == 1 && $Q45_IDLE == 0 ]]; then
    echo 'Disk persistence requires Q45_IDLE=1' >&2
    return 1
fi
if [[ $Q45_CHUNK == 7168 && ( $Q45_IDLE == 0 || $Q45_PERSIST == 1 ) ]]; then
    echo '7168-token chunks require Q45_IDLE=1 and Q45_PERSIST=0' >&2
    return 1
fi
if [[ $Q45_DYNAMIC == 1 ]]; then SHARED_MTP_DEPTH=4; fi
export Q45_PERSIST Q45_IDLE Q45_DYNAMIC

# Resolve selector, trial and replay only in the target deployment.
if [[ -n ${Q45_DEPLOYMENT:-} ]]; then
    unset q45_eight_512k
    return 0
fi

# Bit 0 selects parallel Top-K. Bit 1 opts into grid resizing.
Q45_LONG_MODE=${Q45_LONG_MODE:-$q45_eight_512k}
if [[ ! $Q45_LONG_MODE =~ ^[0-3]$ || ( $q45_eight_512k == 0 && $Q45_LONG_MODE != 0 ) ]]; then
    echo 'Q45_LONG_MODE must be 0..3 for eight 512K slots or 0 otherwise' >&2
    return 1
fi
# Eight-slot Q45 defaults to per-slot telemetry (1) and tool parsing (8).
# Bit 4 opts into sampled edit-copy. Bit 2 is retired.
if [[ $q45_eight_512k == 1 ]]; then
    Q45_SERVING=${Q45_SERVING:-9}
else
    Q45_SERVING=${Q45_SERVING:-0}
fi
if [[ ! $Q45_SERVING =~ ^(0|1|4|5|8|9|12|13|bench)$ || ( $Q45_SERVING != 0 && $q45_eight_512k != 1 ) ]]; then
    echo 'Invalid Q45_SERVING or incompatible profile' >&2
    return 1
fi
export Q45_SERVING
unset q45_eight_512k

# The 7168 check above guarantees RAM-only idle banks. Dynamic drafts and
# selector 1 enable expert overlap and shared checkpoints on that layout.
if [[ $Q45_CHUNK == 7168 && $Q45_DYNAMIC == 1 && $Q45_LONG_MODE == 1 ]]; then
    Q45_TRIAL=${Q45_TRIAL:-34}
else
    Q45_TRIAL=${Q45_TRIAL:-0}
fi
if [[ ! $Q45_TRIAL =~ ^([0-7]|10|18|34|66)$ || ( $Q45_TRIAL != 0 &&
      ( $Q45_DYNAMIC != 1 || $Q45_LONG_MODE != 1 ) ) ]]; then
    echo 'Invalid Q45_TRIAL or incompatible draft and selector settings' >&2
    return 1
fi
if (( Q45_TRIAL > 7 )) && [[ $Q45_CHUNK != 7168 ]]; then
    echo 'Q45 trials above 7 require 7168-token chunks and RAM-only idle banks' >&2
    return 1
fi

# Trial 34 defaults to deterministic sampling with checkpoint affinity.
if [[ $Q45_TRIAL == 34 ]]; then
    Q45_REPLAY=${Q45_REPLAY:-51}
else
    Q45_REPLAY=${Q45_REPLAY:-0}
fi
if [[ ! $Q45_REPLAY =~ ^(0|1|3|7|11|17|49|51|113|177)$ || ( $Q45_REPLAY != 0 && $Q45_TRIAL != 34 ) ]]; then
    echo 'Q45_REPLAY requires 0 or trial 34 with mode 1, 3, 7, 11, 17, 49, 51, 113 or 177' >&2
    return 1
fi
export Q45_LONG_MODE Q45_TRIAL Q45_REPLAY
if [[ $Q45_SERVING == bench || $Q45_SERVING =~ ^(4|5|12|13)$ ]]; then
    if (( !(Q45_REPLAY & 1) )); then
        echo 'Sampled edit-copy requires deterministic Q45 replay' >&2
        return 1
    fi
fi

# Isolate the solo experiments from other geometries and non-coupled sampling.
Q45_PIPELINE=${Q45_PIPELINE:-0}
Q45_LAYER_REUSE=${Q45_LAYER_REUSE:-0}
if [[ ! $Q45_PIPELINE =~ ^(bench|[0-9]|1[0-7]|2[014589])$ ||
      ! $Q45_LAYER_REUSE =~ ^[01]$ ||
      ( ( $Q45_PIPELINE != 0 || $Q45_LAYER_REUSE != 0 ) &&
      ( $PARALLEL != 8 || $CONTEXT != 524288 || $Q45_REPLAY != 51 || $Q45_CACHE_MIB != 2048 ) ) ]]; then
    echo 'Invalid Q45 pipeline or incompatible profile' >&2
    return 1
fi
export Q45_PIPELINE Q45_LAYER_REUSE

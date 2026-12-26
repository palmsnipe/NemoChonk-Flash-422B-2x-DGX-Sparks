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
Q45_PERSIST=${Q45_PERSIST:-0}
if [[ $Q45_PERSIST != 0 && ( $Q45_PERSIST != 1 || $PARALLEL != 8 || $CONTEXT != 524288 || ${Q45_VISION:-0} != 1 ) ]]; then
    echo "Persistence requires Q45_VISION=1 and 8 x 524288" >&2
    return 1
fi
# The RAM banks and disk persistence are separate options. Persistence needs both.
Q45_IDLE=${Q45_IDLE:-$Q45_PERSIST}
Q45_DYNAMIC=${Q45_DYNAMIC:-0}
if [[ ! $Q45_IDLE =~ ^[01]$ || ! $Q45_DYNAMIC =~ ^[01]$ ||
      ( $Q45_PERSIST == 1 && $Q45_IDLE != 1 ) ||
      ( ( $Q45_IDLE == 1 || $Q45_DYNAMIC == 1 || $PREFILL_CHUNK == 7168 ) &&
        ( $PARALLEL != 8 || $CONTEXT != 524288 ) ) ||
      ( $PREFILL_CHUNK == 7168 && ( $Q45_IDLE != 1 || $Q45_PERSIST == 1 ) ) ]]; then
    echo 'Q45 tuning requires eight 512K slots. 7168 uses compact RAM banks without disk snapshots.' >&2
    return 1
fi
if [[ $Q45_DYNAMIC == 1 ]]; then SHARED_MTP_DEPTH=4; fi
export Q45_PERSIST Q45_IDLE Q45_DYNAMIC
# The deployment owns its slot geometry. A forwarding checkout must not
# export its own default into the target launcher.
if [[ -z ${Q45_DEPLOYMENT:-} ]]; then
    # Bit 0 partitions Top-K. Bit 1 resizes CUDA score grids and stays opt-in.
    if [[ $PARALLEL == 8 && $CONTEXT == 524288 ]]; then
        Q45_LONG_MODE=${Q45_LONG_MODE:-1}
    else
        Q45_LONG_MODE=${Q45_LONG_MODE:-0}
        if [[ $Q45_LONG_MODE != 0 ]]; then
            echo "Long-context optimizations require eight 512K slots" >&2
            return 1
        fi
    fi
    [[ $Q45_LONG_MODE =~ ^[0-3]$ ]] || { echo "Q45_LONG_MODE must be 0..3" >&2; return 1; }
    export Q45_LONG_MODE
fi
Q45_CACHE_MIB=${Q45_CACHE_MIB:-2048}
Q45_CHUNK=${Q45_CHUNK:-6144}
[[ "$Q45_ROOT" =~ ^/[a-zA-Z0-9_./-]+$ && $Q45_CACHE_MIB =~ ^(1024|1536|2048|2560|3072|4096)$ && $Q45_CHUNK =~ ^(6144|7168|8192|12256)$ ]] || {
    echo 'Invalid Q45 input directory, projection cache or prefill chunk' >&2; return 1;
}
# Resolve performance bits only in the deployment. In particular, never
# forward a default zero from a four-slot checkout to a tuned eight-slot one.
if [[ -z ${Q45_DEPLOYMENT:-} ]]; then
    # Bit 0: medium selector. Bit 1: decode overlap. Bit 2: wide MTP.
    # Trial 34 combines decode overlap (2) and shared checkpoints (32).
    # Profiling, alternate cache placement and adaptive wide drafts stay opt-in.
    if [[ $PARALLEL == 8 && $CONTEXT == 524288 && $Q45_LONG_MODE == 1 &&
          $Q45_DYNAMIC == 1 && $Q45_CHUNK == 7168 && $Q45_IDLE == 1 && $Q45_PERSIST == 0 ]]; then
        Q45_TRIAL=${Q45_TRIAL:-34}
    else
        Q45_TRIAL=${Q45_TRIAL:-0}
    fi
    if [[ ! $Q45_TRIAL =~ ^([0-7]|10|18|34|66)$ || ( $Q45_TRIAL != 0 &&
        ( $PARALLEL != 8 || $CONTEXT != 524288 || $Q45_DYNAMIC != 1 ||
          $Q45_LONG_MODE != 1 || ${Q45_VISION:-0} != 1 || $Q45_CACHE_MIB != 2048 ) ) ]]; then
        echo 'Invalid Q45_TRIAL or incompatible experiment geometry' >&2
        return 1
    fi
    # All v0.10 modes require the tested checkpoint layout.
    if (( Q45_TRIAL > 7 )) && [[ $Q45_CHUNK != 7168 || $Q45_IDLE != 1 || $Q45_PERSIST != 0 ]]; then
        echo 'Q45 v0.10 modes require 7168-token chunks and RAM-only idle banks' >&2
        return 1
    fi
    # Default to coupled sampling with checkpoint affinity on the tested layout.
    if [[ $Q45_TRIAL == 34 ]]; then
        Q45_REPLAY=${Q45_REPLAY:-51}
    else
        Q45_REPLAY=${Q45_REPLAY:-0}
    fi
    if [[ ! $Q45_REPLAY =~ ^(0|1|3|7|11|17|49|51|113|177)$ || ( $Q45_REPLAY != 0 && $Q45_TRIAL != 34 ) ]]; then
        echo 'Q45_REPLAY requires 0 or trial 34 with mode 1, 3, 7, 11, 17, 49, 51, 113 or 177' >&2
        exit 1
    fi
    export Q45_TRIAL Q45_REPLAY
fi

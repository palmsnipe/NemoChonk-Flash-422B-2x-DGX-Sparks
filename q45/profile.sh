# Experimental sharded Q45. Inherit fabric, container, model paths and both guards from P25.
source ./config.sh
[[ $KV_SHARD == 1 && $PREFILL_STAGE == 1 && $PARALLEL == 4 && $CONTEXT == 1048576 ]] || {
    echo "Q45 requires PROFILE=max-context in local.sh" >&2; return 1;
}
Q45_ROOT=${Q45_ROOT:-"$HOME/mistral-5-flash-nemochonk-422b-2x-spark"}
Q45_CACHE_MIB=${Q45_CACHE_MIB:-2048}
Q45_CHUNK=${Q45_CHUNK:-6144}
[[ "$Q45_ROOT" =~ ^/[a-zA-Z0-9_./-]+$ && $Q45_CACHE_MIB =~ ^(1024|1536|2048|2560|3072|4096)$ && $Q45_CHUNK =~ ^(6144|8192|12256)$ ]] || {
    echo 'Invalid Q45 input directory, projection cache or prefill chunk' >&2; return 1;
}

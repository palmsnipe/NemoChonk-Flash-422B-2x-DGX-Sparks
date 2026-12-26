# Build-time selection only. Source after q45/profile.sh has validated the
# deployment. A forwarded launcher never chooses the target's CUDA module.
if [[ ! ${Q45_W2:-0} =~ ^[01]$ || ! ${Q45_TRAFFIC:-0} =~ ^[01]$ ]]; then
    echo 'Q45_TRAFFIC and Q45_W2 must be 0 or 1' >&2
    return 1
fi
if [[ ${Q45_W2:-0} == 1 && ${Q45_TRAFFIC:-0} == 1 ]]; then
    echo 'Choose either Q45_TRAFFIC or Q45_W2' >&2
    return 1
fi

# Trial 34 requires tuned eight-slot geometry, vision, the 2 GiB projection
# cache and RAM-only checkpoints. Explicit W2-only builds take precedence.
if [[ ${Q45_TRIAL:-0} == 34 && ${Q45_REPLAY:-0} == 51 && ${Q45_W2:-0} == 0 ]]; then
    Q45_TRAFFIC=${Q45_TRAFFIC:-1}
else
    Q45_TRAFFIC=${Q45_TRAFFIC:-0}
fi

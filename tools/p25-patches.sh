# Sourced by build.sh from the recipe root.
patch_list=("$PWD"/patches/p25/*.patch)
case "${K5_COLUMNS:-0}" in
    0) ;;
    1) patch_list+=("$PWD/patches/optional/k5-columns.patch") ;;
    *) echo 'K5_COLUMNS must be 0 or 1.' >&2; exit 1 ;;
esac
# Compare one CUDA change against the normal P25 series at a time.
case "${BLACKWELL_TRIAL:-off}" in
    off) ;;
    attention|compact|adaptive|projection|experts)
        if [[ "${K5_COLUMNS:-0}" != 0 ]]; then
            echo 'Disable K5_COLUMNS before selecting a Blackwell trial.' >&2
            return 1
        fi
        patch_list+=("$PWD/patches/optional/blackwell-$BLACKWELL_TRIAL.patch")
        ;;
    *) echo 'BLACKWELL_TRIAL must be off, attention, compact, adaptive, projection or experts.' >&2; return 1 ;;
esac

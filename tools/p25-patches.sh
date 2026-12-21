# Sourced from the recipe root by build.sh and CI. Check names, order and
# contents together so a stray local patch cannot change the frozen build.
patch_list=("$PWD"/patches/p25/*.patch)
if ! (cd patches/p25 && sha256sum ./*.patch) | cmp -s - patches/p25/SHA256SUMS; then
    echo 'The P25 patch series differs from the frozen manifest. Check patches/p25 before building.' >&2
    return 1
fi

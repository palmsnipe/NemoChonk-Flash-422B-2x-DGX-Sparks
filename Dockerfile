# Standalone toolchain. The runtime needs the same CUDA and RoCE libraries.
FROM nvcr.io/nvidia/pytorch:26.07-py3
RUN apt-get update && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core xz-utils curl ca-certificates
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
RUN set -eu; file=zig-aarch64-linux-${ZIG_VERSION}.tar.xz; \
    curl -fsSL --retry 3 "https://ziglang.org/download/${ZIG_VERSION}/$file" -o /tmp/zig.tar.xz; \
    echo "$ZIG_SHA256  /tmp/zig.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/zig; tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1; \
    /opt/zig/zig version

// Grouped W1 writes rotated half activations only when W2 uses EXL3.
// Other widths, fallback formats and prefill keep the original kernels.
pub fn paired(prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32) bool {
    return !prefill and rows >= 1 and rows <= 24 and hidden == 7168 and latent == 1536 and routes == 10;
}

pub fn first(prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32, bits: u8, rotated: bool) bool {
    return bits == 3 and rotated and paired(prefill, rows, hidden, latent, routes);
}

test "decode-only grouped projections and fallback layouts" {
    const expect = @import("std").testing.expect;
    for (0..33) |b| {
        const rows: i32 = @intCast(b);
        try expect(first(false, rows, 7168, 1536, 10, 3, true) == (rows >= 1 and rows <= 24));
        try expect(!first(false, rows, 7168, 1536, 10, 2, true));
        try expect(!first(false, rows, 7168, 1536, 10, 3, false));
        try expect(!paired(true, rows, 7168, 1536, 10));
        try expect(!paired(false, rows, 3584, 1536, 10));
        try expect(!paired(false, rows, 7168, 768, 10));
        try expect(!paired(false, rows, 7168, 1536, 8));
    }
}

pub const Choice = enum { stock, cache8, cache16 };

pub fn chooseW1(prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32, bits: u8, rotated: bool) Choice {
    if (!first(prefill, rows, hidden, latent, routes, bits, rotated)) return .stock;
    if (rows == 1) return .cache8;
    // The stock fused rotation wins with small, scattered expert groups.
    return if (rows <= 8) .stock else .cache16;
}

pub fn chooseW2(prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32) Choice {
    if (!paired(prefill, rows, hidden, latent, routes)) return .stock;
    return if (rows <= 8) .cache8 else .cache16;
}

test "split at eight verification rows, not eight client slots" {
    const expect = @import("std").testing.expect;
    for (1..25) |b| {
        const rows: i32 = @intCast(b);
        const w1 = chooseW1(false, rows, 7168, 1536, 10, 3, true);
        const w2 = chooseW2(false, rows, 7168, 1536, 10);
        try expect(w1 == (if (rows == 1) Choice.cache8 else if (rows <= 8) Choice.stock else Choice.cache16));
        try expect(w2 == (if (rows <= 8) Choice.cache8 else Choice.cache16));
        try expect(chooseW1(true, rows, 7168, 1536, 10, 3, true) == .stock);
        try expect(chooseW2(true, rows, 7168, 1536, 10) == .stock);
    }
}

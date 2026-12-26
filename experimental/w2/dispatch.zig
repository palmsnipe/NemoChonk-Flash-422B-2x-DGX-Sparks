// Eligibility is checked while recording graphs as well as for eager launches.
// W2 uses the original strides, route masks, FP32 scratch and reduction.
pub fn eligible(prefill: bool, rows: i32, k: i32, n: i32, routes: i32) bool {
    return !prefill and rows >= 1 and rows <= 24 and k == 7168 and n == 1536 and routes == 10;
}

test "grouped W2 fallback and verification bounds" {
    const expect = @import("std").testing.expect;
    for (0..33) |b| {
        const rows: i32 = @intCast(b);
        try expect(eligible(false, rows, 7168, 1536, 10) == (rows >= 1 and rows <= 24));
        try expect(!eligible(true, rows, 7168, 1536, 10));
        try expect(!eligible(false, rows, 3584, 1536, 10));
        try expect(!eligible(false, rows, 7168, 768, 10));
        try expect(!eligible(false, rows, 7168, 1536, 8));
    }
}

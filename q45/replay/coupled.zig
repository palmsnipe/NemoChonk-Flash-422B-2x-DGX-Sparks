// Shared Gumbel draws. Only the target chooses committed tokens.
// The draft can skip work, but it cannot advance a stream's random state.
const std = @import("std");
const rows = @import("tp_plan.zig").max_verify_rows;
const row_salt: u64 = 0x9e3779b97f4a7c15;

pub fn key(rng: *const std.Random.DefaultPrng) u64 {
    var copy = rng.*;
    return copy.random().int(u64);
}

pub fn draw(k: u64, pos: usize) u64 {
    // Position of the input that produced the logits. Preserve draw zero.
    return k +% (pos *% 0xd1342543de82ef95);
}

pub fn lane(seed: u64, row: usize) u64 {
    // Undo ml5_hash32's batch salt before it mixes in the vocabulary ID.
    return seed ^ (row *% row_salt);
}

pub const Params = extern struct {
    seeds: [rows]u64 = @splat(0),
    temps: [rows]f32 = @splat(0),
    top_ps: [rows]f32 = @splat(0),
    min_ps: [rows]f32 = @splat(0),

    pub fn set(p: *Params, r: usize, seed: u64, temp: f32, top_p: f32, min_p: f32) void {
        p.seeds[r] = lane(seed, r);
        p.temps[r] = temp;
        p.top_ps[r] = top_p;
        p.min_ps[r] = min_p;
    }

    pub fn sample(p: *const Params, eng: anytype, n: usize) !void {
        std.debug.assert(n > 0 and n <= rows);
        // Proposals have finished. Reuse their dead logits on the same stream.
        const base = eng.mtp.draft_logits;
        try eng.cuda.htodAsync(base, std.mem.asBytes(p), eng.stream);
        var logits = eng.logits_buf;
        var t = base + @offsetOf(Params, "temps");
        var tp = base + @offsetOf(Params, "top_ps");
        var mp = base + @offsetOf(Params, "min_ps");
        var sd = base + @offsetOf(Params, "seeds");
        var out = eng.mtp.d_sample_out;
        var b: i32 = @intCast(n);
        var v: i32 = @intCast(eng.cfg.vocab_size);
        var args = [_]?*anyopaque{ &logits, &t, &tp, &mp, &sd, &out, &b, &v };
        try eng.cuda.launchOn(eng.stream, eng.k.sample_topp_bf16, .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
};

test "regrouping, rollback and changing draft depth preserve target draws" {
    const rng = std.Random.DefaultPrng.init(0);
    const k = key(&rng);
    for (1..9) |n| {
        for (1..5) |width| {
            if (n * width > rows) continue;
            for (0..n) |i| {
                var p: Params = .{};
                for (0..width) |j| {
                    const r = i * width + j;
                    p.set(r, draw(key(&rng), 7168 + j), 0.6, 0.95, 0);
                    const salt: u64 = 0x9e3779b97f4a7c15;
                    const target = p.seeds[r] ^ (r *% salt);
                    try std.testing.expectEqual(draw(k, 7168 + j), target);
                    try std.testing.expectEqual(lane(target, i) ^ (i *% salt), target);
                    try std.testing.expect(target != draw(k, 7169 + j));
                }
            }
        }
    }
}

pub fn splitAt(off: usize, end: usize, chunk: usize, tail: usize, guard: u8, enabled: bool) usize {
    if (!enabled) return 0;
    const limit = if (off < tail) tail else end;
    if (limit - off > chunk - off % chunk) return 0;
    const rel = @import("cuda_prefix.zig").internalAnchor(guard, limit - off);
    return if (rel > 0) off + rel else 0;
}

test "a split cannot move a mark past the grid, re-split its tail or skip a row" {
    try std.testing.expectEqual(0, splitAt(0, 12341, 7168, 12339, 4, true));
    try std.testing.expectEqual(12272, splitAt(7168, 12341, 7168, 12339, 4, true));
    try std.testing.expectEqual(0, splitAt(12272, 12341, 7168, 12339, 4, true));
    try std.testing.expectEqual(0, splitAt(7168, 12341, 7168, 12339, 4, false));
}

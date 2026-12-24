//! FITQ 2.0 native streams and per-expert signs. One scratch region per rank.
//! This path is serialized on the engine stream, with no branch overlap.
const std = @import("std");
const api = @import("cuda_api.zig");
const Ptr = api.CUdeviceptr;
const Fn = api.CUfunction;
pub const scratch_bytes = 96 << 20;

pub const Module = struct {
    mod: api.CUmodule,
    input: Fn,
    w35: Fn,
    w5: Fn,
    w6: Fn,
    w5x4: Fn,
    w6x4: Fn,
    output: Fn,
    merge: Fn,
    scratch: Ptr = 0,

    pub fn load(c: *const api.Cuda) !Module {
        const m = try c.loadModule(@embedFile("fitq.cubin"));
        errdefer _ = c.cuModuleUnload(m);
        return .{
            .mod = m,
            .input = try c.getFn(m, "fitq_input"),
            .w35 = try c.getFn(m, "fitq_35"),
            .w5 = try c.getFn(m, "fitq_5"),
            .w6 = try c.getFn(m, "fitq_6"),
            .w5x4 = try c.getFn(m, "fitq_5x4"),
            .w6x4 = try c.getFn(m, "fitq_6x4"),
            .output = try c.getFn(m, "fitq_output"),
            .merge = try c.getFn(m, "fitq_merge"),
        };
    }
};

pub fn streamBytes(n: usize, k: usize, words: usize) usize {
    return (n / 16) * (k / 16) * words * 4;
}
pub fn metaBytes(n: usize, k: usize) usize {
    return 4 * n + (n + k) / 8;
}

fn mat(eng: anytype, codes: Ptr, scales: Ptr, ids: Ptr, src: Ptr, dst: Ptr, rows: usize, n: usize, k: usize, mode: i32, words: u8) !void {
    const m = &eng.k.fitq;
    if (rows == 0 or n % 128 != 0 or k % 128 != 0 or rows * k / 128 * 132 > 16 << 20 or rows * n * 4 > 64 << 20 or m.scratch == 0)
        return error.BadFitqShape;
    const four = rows >= 4 and words != 28;
    const op = switch (words) {
        28 => m.w35,
        40 => if (four) m.w5x4 else m.w5,
        48 => if (four) m.w6x4 else m.w6,
        else => return error.BadFitqCode,
    };
    var w = codes;
    var meta = scales;
    var sel = ids;
    var x = src;
    var y = dst;
    var quant = m.scratch;
    var z = quant + (16 << 20);
    var nn: i32 = @intCast(n);
    var kk: i32 = @intCast(k);
    var b: i32 = @intCast(rows);
    var kind = mode;
    var a = [_]?*anyopaque{ &x, &meta, &sel, &quant, &nn, &kk, &kind };
    var d = [_]?*anyopaque{ &w, &meta, &sel, &quant, &z, &nn, &kk, &b };
    var o = [_]?*anyopaque{ &z, &meta, &sel, &y, &nn, &kk, &kind };
    try eng.cuda.launchOn(eng.stream, m.input, .{ @intCast(k / 128), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &a);
    try eng.cuda.launchOn(eng.stream, op, .{ @intCast(n / 16), @intCast(if (four) (rows + 3) / 4 else rows), 1 }, .{ 128, 1, 1 }, 0, &d);
    try eng.cuda.launchOn(eng.stream, m.output, .{ @intCast(n / 128), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &o);
}

pub fn linear(eng: anytype, lin: anytype, x: Ptr, y: Ptr, b: i32, n0: i32, k0: i32) !void {
    const n: usize = @intCast(n0);
    const k: usize = @intCast(k0);
    if (n != lin.fq_n or k != lin.fq_k) return error.BadFitqTP;
    const count: usize = @intCast(b);
    var i: usize = 0;
    while (i < count) : (i += 128) {
        try mat(eng, lin.w, lin.scale, 0, x + i * k * 2, y + i * n * 2, @min(count - i, 128), n, k, if (n == 131072) 3 else 0, lin.fq_words);
    }
}

pub fn experts(eng: anytype, m: anytype, output: Ptr, b: i32, width: i32) !void {
    const count: usize = @intCast(b);
    const h: usize = @intCast(width);
    const f = &eng.k.fitq;
    if (h > 7168 or eng.cfg.moe.num_experts_per_tok != 10 or eng.cfg.moe.expert_latent_dim != 1536)
        return error.BadFitqExperts;
    var i: usize = 0;
    while (i < count) : (i += 128) {
        // Widen before multiplying by ten routes. @min(..., 128) alone infers u8.
        const rows: usize = @min(count - i, 128);
        const ids = eng.top_ids + i * 10 * 4;
        var partial = f.scratch + (80 << 20);
        var weights = eng.top_weights + i * 10 * 4;
        var y = output + i * 1536 * 2;
        try mat(eng, m.w1_codes, m.w1_scales, ids, eng.latent_in + i * 1536 * 2, eng.moe_inter, rows * 10, h, 1536, 1, 28);
        try mat(eng, m.w2_codes, m.w2_scales, ids, eng.moe_inter, partial, rows * 10, 1536, h, 2, 28);
        var a = [_]?*anyopaque{ &partial, &weights, &y };
        try eng.cuda.launchOn(eng.stream, f.merge, .{ 12, @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &a);
    }
}

// Each supported TP2 (N,K) pair has a unique packed size including the row metadata.
// The launch path also checks against the dimensions requested by the graph.
pub fn columns(n: usize, bytes: usize, words: u8) !usize {
    const base = n * 33 / 8;
    if (bytes <= base or words != 40 and words != 48) return error.BadFitqSize;
    return (bytes - base) * 64 / (n * @as(usize, words) + 8);
}
pub fn rowCount(bytes: usize, words: u8) !usize {
    var result: usize = 0;
    for ([_]usize{ 256, 1024, 1280, 1536, 2560, 3584, 3840, 4096, 5632, 7680, 11264, 131072 }) |n| {
        const k = columns(n, bytes, words) catch continue;
        if (k == 0 or k > 11264 or k % 128 != 0 or streamBytes(n, k, words) + metaBytes(n, k) != bytes) continue;
        if (result != 0) return error.AmbiguousFitqSize;
        result = n;
    }
    if (result == 0) return error.BadFitqSize;
    return result;
}

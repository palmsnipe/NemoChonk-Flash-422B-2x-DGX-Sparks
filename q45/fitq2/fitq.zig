//! FITQ 2.0 native streams and per-expert signs. One scratch region per rank.
//! This path is serialized on the engine stream, with no branch overlap.
const std = @import("std");
const api = @import("cuda_api.zig");
const Ptr = api.CUdeviceptr;
const Fn = api.CUfunction;
// Up to 512 tokens x 10 expert routes. Keep products, quantized
// activations, weighted outputs and the work list in separate ranges.
const input_end = 48 << 20;
const product_end = input_end + (144 << 20);
const routes_at = product_end + (16 << 20);
pub const scratch_bytes = routes_at + (1 << 20);
const group_threshold = 48;
const expert_chunk = 512;

pub const Module = struct {
    mod: api.CUmodule,
    routes: Fn,
    m35: Fn,
    m5: Fn,
    m6: Fn,
    s5: Fn,
    s6: Fn,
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
            .routes = try c.getFn(m, "fitq_routes"),
            .m35 = try c.getFn(m, "fitq_m35"),
            .m5 = try c.getFn(m, "fitq_m5"),
            .m6 = try c.getFn(m, "fitq_m6"),
            .s5 = try c.getFn(m, "fitq_s5"),
            .s6 = try c.getFn(m, "fitq_s6"),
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
    if (rows == 0 or n % 128 != 0 or k % 128 != 0 or rows * k / 128 * 132 > input_end or rows * n * 4 > product_end - input_end or m.scratch == 0)
        return error.BadFitqShape;
    const grouped = words == 28 and rows >= group_threshold * 10;
    const dense = words == 40 or words == 48;
    const tensor = grouped or (dense and (rows >= 4 or words == 40));
    const split = tensor and dense and n <= 11264;
    const op = switch (words) {
        28 => if (grouped) m.m35 else m.w35,
        40 => if (split) m.s5 else m.m5,
        48 => if (split) m.s6 else if (tensor) m.m6 else m.w6,
        else => return error.BadFitqCode,
    };
    var w = codes;
    var meta = scales;
    var sel = ids;
    var x = src;
    var y = dst;
    var quant = m.scratch;
    var z = quant + input_end;
    var group_map = if (grouped) quant + routes_at else ids;
    const tiles = if (grouped) (rows + 7) / 8 + 256 else if (tensor) (rows + 7) / 8 else rows;
    const threads: u32 = if (tensor and !split) 32 else 128;
    var nn: i32 = @intCast(n);
    var kk: i32 = @intCast(k);
    var b: i32 = @intCast(rows);
    var kind = mode;
    var a = [_]?*anyopaque{ &x, &meta, &sel, &quant, &nn, &kk, &kind };
    var d = [_]?*anyopaque{ &w, &meta, &group_map, &quant, &z, &nn, &kk, &b };
    var o = [_]?*anyopaque{ &z, &meta, &sel, &y, &nn, &kk, &kind };
    if (grouped and mode == 1) {
        // W2 consumes the same map immediately after W1 on the engine stream.
        var args = [_]?*anyopaque{ &sel, &group_map, &b };
        try eng.cuda.launchOn(eng.stream, m.routes, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    }
    try eng.cuda.launchOn(eng.stream, m.input, .{ @intCast(k / 128), @intCast(rows), 1 }, .{ 128, 1, 1 }, 0, &a);
    try eng.cuda.launchOn(eng.stream, op, .{ @intCast(n / 16), @intCast(tiles), 1 }, .{ threads, 1, 1 }, 0, &d);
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
    while (i < count) : (i += expert_chunk) {
        // Widen before multiplying by ten routes. Avoid narrowing the route count to the tile size.
        const rows: usize = @min(count - i, expert_chunk);
        const ids = eng.top_ids + i * 10 * 4;
        var partial = f.scratch + product_end;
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

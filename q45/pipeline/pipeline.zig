//! C1 experiments. Only bench mode permits per-request overrides.
const std = @import("std");
const api = @import("cuda_api.zig");

pub fn setting() []const u8 {
    return std.mem.span(std.c.getenv("TF_Q45_PIPE") orelse return "0");
}
pub fn bench() bool {
    return std.mem.eql(u8, setting(), "bench");
}
pub fn mask() u8 {
    return std.fmt.parseInt(u8, setting(), 10) catch 0;
}
pub fn reuse() bool {
    return std.mem.eql(u8, std.mem.span(std.c.getenv("TF_Q45_REUSE") orelse return false), "1");
}
pub fn valid(n: i64) bool {
    return n >= 0 and n <= 31 and (n & 18) != 18;
}
pub fn draftTemp(flags: u8, t: f32) f32 {
    if (flags & 2 != 0) return t * 0.90;
    if (flags & 16 != 0) return t * 1.10;
    return t;
}
pub fn now() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

// CUDA timestamps include waits in this stream. Reuse events only after the
// existing result readback fence. The inter-round gap can include other work.
pub const Timer = struct {
    ev: [5]api.CUevent = @splat(null),
    previous: bool = false,

    pub fn mark(t: *Timer, e: anytype, i: usize) !void {
        if (e.solo_flags & 8 == 0) {
            t.previous = false;
            return;
        }
        if (t.ev[i] == null) try api.check(e.cuda.cuEventCreate(&t.ev[i], 0));
        try api.check(e.cuda.cuEventRecord(t.ev[i], e.stream));
    }
    fn us(t: *Timer, e: anytype, i: usize, j: usize) i64 {
        var ms: f32 = 0;
        if (e.cuda.cuEventElapsedTime(&ms, t.ev[i], t.ev[j]) != 0) return -1;
        return @intFromFloat(ms * 1000.0);
    }
    pub fn report(t: *Timer, e: anytype, depth: usize, accepted: usize, sync_ns: u64) !void {
        if (e.solo_flags & 8 == 0) return;
        const gap: i64 = if (t.previous) t.us(e, 4, 0) else -1;
        try t.mark(e, 4);
        t.previous = true;
        std.debug.print("[pipe] rank={d} mask={d} depth={d} accepted={d} draft_us={d} verify_us={d} sample_us={d} gap_us={d} sync_us={d}\n", .{
            e.tp.rank, e.solo_flags, depth, accepted, t.us(e, 0, 1), t.us(e, 1, 2), t.us(e, 2, 3), gap, sync_ns / 1000,
        });
    }
    pub fn deinit(t: *Timer, d: *api.Cuda) void {
        for (t.ev) |ev| if (ev != null) {
            _ = d.cuEventDestroy_v2(ev);
        };
    }
};
test "control byte reserves three low bits for depth" {
    for (0..32) |bits| {
        const n: u8 = @intCast(bits);
        for (1..5) |d| {
            const wire = (n << 3) | @as(u8, @intCast(d));
            try std.testing.expect(wire >> 3 == n and wire & 7 == d);
        }
    }
    try std.testing.expect(!valid(-1) and !valid(18) and !valid(32) and valid(29));
    try std.testing.expect(draftTemp(5, 1) == 1 and draftTemp(2, 1) < 1 and draftTemp(16, 1) > 1);
}

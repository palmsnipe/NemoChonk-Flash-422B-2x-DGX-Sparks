// TensorFold records one target graph per sequence count and draft depth.
// The width comes from recordBatch, never from allocated capacity or rows alone.
const std = @import("std");
pub const Choice = enum { stock, cache8, cache16 };

fn layout(prefill: bool, width: i32, rows: i32, hidden: i32, latent: i32, routes: i32) bool {
    return !prefill and width >= 1 and width <= 8 and rows >= width and rows <= 24 and
        @rem(rows, width) == 0 and hidden == 7168 and latent == 1536 and routes == 10;
}

fn select(width: i32, rows: i32, up: bool) Choice {
    // Only these widths improved consistently in the paired traffic test.
    if (width != 2 and width != 8) return .stock;
    if (rows > 8) return .cache16;
    return if (up) .stock else .cache8;
}

const Geometry = struct {
    up: ?Choice = null,
    down: ?Choice = null,
    reported: bool = false,
};

pub const Policy = struct {
    width: i32 = 0,
    // CPU-only diagnostics. Eager recording and graph capture make the
    // same selection. No call, synchronization or allocation on the GPU.
    recorded: [8][24]Geometry = @splat(@splat(.{})),

    pub fn chooseW1(self: *Policy, prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32, bits: u8, rotated: bool) Choice {
        if (bits != 3 or !rotated or !layout(prefill, self.width, rows, hidden, latent, routes)) return .stock;
        const choice = select(self.width, rows, true);
        self.recorded[@intCast(self.width - 1)][@intCast(rows - 1)].up = choice;
        return choice;
    }

    pub fn chooseW2(self: *Policy, prefill: bool, rows: i32, hidden: i32, latent: i32, routes: i32) Choice {
        if (!layout(prefill, self.width, rows, hidden, latent, routes)) return .stock;
        const choice = select(self.width, rows, false);
        self.recorded[@intCast(self.width - 1)][@intCast(rows - 1)].down = choice;
        return choice;
    }

    // Report once when a width is actually used, not merely captured.
    pub fn observed(self: *Policy, n: usize, rows: usize, graph: bool) void {
        if (n == 0 or n > 8 or rows == 0 or rows > 24) return;
        const entry = &self.recorded[n - 1][rows - 1];
        if (entry.reported) return;
        entry.reported = true;
        std.debug.print("[Traffic] replay n={d} rows={d} graph={} w1={s} w2={s}\n", .{
            n, rows, graph,
            if (entry.up) |v| @tagName(v) else "unseen",
            if (entry.down) |v| @tagName(v) else "unseen",
        });
    }
};

test "identical row counts can select different graph kernels" {
    const expect = std.testing.expect;
    var policy: Policy = .{};
    for ([_]i32{ 4, 8, 4 }) |width| {
        policy.width = width;
        const desired: Choice = if (width == 8) .cache16 else .stock;
        try expect(policy.chooseW1(false, 16, 7168, 1536, 10, 3, true) == desired);
        try expect(policy.chooseW2(false, 16, 7168, 1536, 10) == desired);
    }
    try expect(policy.recorded[3][15].up.? == .stock);
    try expect(policy.recorded[7][15].up.? == .cache16);
}

test "all widths and row counts with fallback on unsupported geometry" {
    const expect = std.testing.expect;
    var policy: Policy = .{};
    for (0..10) |i| {
        policy.width = @intCast(i);
        for (0..33) |b| {
            const rows: i32 = @intCast(b);
            const tuned = (i == 2 or i == 8) and b != 0 and b <= 24 and b % i == 0;
            const up: Choice = if (tuned and b > 8) .cache16 else .stock;
            const down: Choice = if (tuned and b <= 8) .cache8 else up;
            try expect(policy.chooseW1(false, rows, 7168, 1536, 10, 3, true) == up);
            try expect(policy.chooseW2(false, rows, 7168, 1536, 10) == down);
            try expect(policy.chooseW1(false, rows, 7168, 1536, 10, 2, true) == .stock);
            try expect(policy.chooseW1(false, rows, 7168, 1536, 10, 3, false) == .stock);
            try expect(policy.chooseW1(true, rows, 7168, 1536, 10, 3, true) == .stock);
            try expect(policy.chooseW2(true, rows, 7168, 1536, 10) == .stock);
            try expect(policy.chooseW2(false, rows, 3584, 1536, 10) == .stock);
            try expect(policy.chooseW2(false, rows, 7168, 768, 10) == .stock);
            try expect(policy.chooseW2(false, rows, 7168, 1536, 8) == .stock);
        }
    }
}

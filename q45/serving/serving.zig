//! Q45 serving experiments. No token text or request identifiers in metrics.
const std = @import("std");

pub const telemetry = 1;
// Bit 2 is retired. Preserve the other values for benchmark comparisons.
pub const edits = 4;
pub const tools = 8;
pub const defaults = telemetry | tools;

// Zero is an explicit control. Only absent fields get the profile defaults.
pub fn benchMask(value: ?std.json.Value) ?u8 {
    const v = value orelse return defaults;
    if (v != .integer or v.integer < 0 or v.integer > 15) return null;
    const bits: u8 = @intCast(v.integer);
    return if (bits & ~@as(u8, defaults | edits) == 0) bits else null;
}

pub const Lane = struct {
    gaps: u64 = 0,
    elapsed: u64 = 0,
    peak: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,

    pub fn deliver(self: *Lane, last: *i96, at: i96, count: usize) void {
        // Tokens delivered together have zero scheduler-side separation.
        self.gaps += count - @as(usize, @intFromBool(last.* == 0));
        if (last.* != 0) {
            const gap: u64 = @intCast(@max(0, at - last.*));
            self.elapsed += gap;
            self.peak = @max(self.peak, gap);
        }
        last.* = at;
    }
};

pub const Stats = struct {
    slots: [8]Lane = @splat(.{}),
    copies: u64 = 0,
    copy_tokens: u64 = 0,
    copy_matches: u64 = 0,

    pub fn render(self: *const Stats, a: std.mem.Allocator, base: []const u8, lanes: usize) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, base);
        for (self.slots[0..@min(lanes,8)],0..) |v,i| {
            inline for (.{ "gap_count","gap_ns_total","gap_ns_max","drafted_total","accepted_total" },
                        .{ v.gaps,v.elapsed,v.peak,v.drafted,v.accepted }) |key,value|
                try out.print(a, "tensorfold:q45_" ++ key ++ "{{slot=\"{d}\"}} {d}\n", .{i,value});
        }
        inline for (.{ "copy_rounds","copy_drafts","copy_matches" },
                    .{self.copies,self.copy_tokens,self.copy_matches}) |key,value|
            try out.print(a, "tensorfold:q45_" ++ key ++ "_total {d}\n", .{value});
        return out.toOwnedSlice(a);
    }
};

// Find an exact, unambiguous resumable span after a local edit. Only the
// original request's own prediction and prompt are eligible for proposals.
pub fn propose(source: []const u32, generated: []const u32, out: []i32) bool {
    if (generated.len < 5 or source.len < 5 + out.len) return false;
    const data = source[source.len -| 16384 ..];
    var width = @min(12,generated.len);
    while (width >= 5) : (width -= 1) {
        if (data.len < width + out.len) continue;
        const tail = generated[generated.len - width ..];
        var end = data.len - out.len;
        var found: ?usize = null;
        while (end >= width) : (end -= 1) {
            if (data[end-1] != tail[width-1] or !std.mem.eql(u32, data[end-width..end], tail)) continue;
            if (found != null) return false;
            found = end;
        }
        if (found) |pos| {
            for (data[pos..][0..out.len],out) |id,*dest| dest.* = @intCast(id);
            return true;
        }
    }
    return false;
}

test "gaps exclude TTFT and never cross requests" {
    var lane: Lane = .{};
    var last:i96=0;
    lane.deliver(&last, 10, 1);
    lane.deliver(&last, 20, 3);
    last=0;
    lane.deliver(&last, 120, 1);
    try std.testing.expect(lane.gaps==3 and lane.elapsed==10 and lane.peak==10);
}
test "serving defaults leave sampled copy off and reject retired flags" {
    try std.testing.expect(benchMask(null) == 9);
    try std.testing.expect(benchMask(.{ .integer = 0 }) == 0);
    try std.testing.expect(benchMask(.{ .integer = 13 }) == 13);
    for ([_]i64{ -1, 2, 15, 16, 4294967296 }) |n|
        try std.testing.expect(benchMask(.{ .integer = n }) == null);
    try std.testing.expect(benchMask(.{ .bool = true }) == null);
}
test "unique suffix, ambiguity, and source end" {
    var d: [2]i32=undefined;
    const tail=&[_]u32{1,2,3,4,5};
    try std.testing.expect(propose(&.{0,1,2,3,4,5,42,17},tail,&d));
    try std.testing.expect(d[0]==42 and d[1]==17);
    try std.testing.expect(!propose(&.{1,2,3,4,5,42,17,1,2,3,4,5,1,1},tail,&d));
    try std.testing.expect(!propose(tail,tail,&d));
}

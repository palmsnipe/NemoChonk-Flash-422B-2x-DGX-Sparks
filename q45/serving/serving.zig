//! Q45 serving experiments. No token text or request identifiers in metrics.
const std = @import("std");

pub const telemetry = 1;
pub const tune = 2;
pub const edits = 4;
pub const tools = 8;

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
    probes: u64 = 0,
    rollbacks: u64 = 0,
    yields: u64 = 0,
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
        inline for (.{ "depth_trials","depth_rollbacks","prefill_yields","copy_rounds","copy_drafts","copy_matches" },
                    .{self.probes,self.rollbacks,self.yields,self.copies,self.copy_tokens,self.copy_matches}) |key,value|
            try out.print(a, "tensorfold:q45_" ++ key ++ "_total {d}\n", .{value});
        return out.toOwnedSlice(a);
    }
};

// Alternate control and challenger windows per occupancy. Keep the entropy
// cap and output budget authoritative. Compare wall time per delivered token.
pub const Governor = struct {
    reference: u64 = 0,
    ns: u64 = 0,
    tokens: u64 = 0,
    samples: usize = 0,
    trial: bool = false,
    remaining: usize = 0,

    pub fn observe(self: *Governor, elapsed: u64, tokens: usize) bool {
        if (tokens == 0) return false;
        self.ns += elapsed;
        self.tokens += tokens;
        self.samples += 1;
        if (self.samples < 8) return false;
        const cost = self.ns / self.tokens;
        self.ns = 0;
        self.tokens = 0;
        self.samples = 0;
        if (!self.trial) {
            self.reference = cost;
            self.trial = true;
            self.remaining = 3;
            return false;
        }
        self.remaining -= 1;
        const worse = cost * 100 >= self.reference * 97;
        if (worse or self.remaining == 0) self.trial = false;
        return worse;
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
test "reject slower speculative canary and periodically refresh faster one" {
    var gov: Governor=.{};
    for (0..8) |_| _ = gov.observe(80,8);
    try std.testing.expect(gov.trial);
    for (0..8) |_| _ = gov.observe(70,8);
    try std.testing.expect(gov.trial);
    for (0..7) |_| _ = gov.observe(90,8);
    try std.testing.expect(gov.observe(90,8) and !gov.trial);
}
test "unique suffix, ambiguity, and source end" {
    var d: [2]i32=undefined;
    const tail=&[_]u32{1,2,3,4,5};
    try std.testing.expect(propose(&.{0,1,2,3,4,5,42,17},tail,&d));
    try std.testing.expect(d[0]==42 and d[1]==17);
    try std.testing.expect(!propose(&.{1,2,3,4,5,42,17,1,2,3,4,5,1,1},tail,&d));
    try std.testing.expect(!propose(tail,tail,&d));
}

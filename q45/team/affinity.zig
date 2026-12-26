// Rank zero chooses the destination and publishes only completed states.
// No additional tensor storage or client-provided session identifiers.
const std = @import("std");
const pref = @import("cuda_prefix.zig");
const sibling = @import("sibling.zig");
const lanes = 8;
const slice = 2048;

pub fn validPin(pos: u64, stride: usize, enabled: bool) bool {
    return stride != 0 and (pos % stride == 0 or
        (enabled and pos >= stride and pos % stride % slice == 0));
}

// Keep the existing grid policy as the lower bound. Move the mark up to
// a completed interleave slice only if every beneficiary can use it.
pub fn refine(producer: anytype, active: anytype, stride: usize, quantum: usize, base: usize) usize {
    if (!producer.allow_sibling or quantum != slice or stride != 7168 or
        producer.prefill_offset <= producer.prefix_matched) return base;
    var floor = base;
    var limit = producer.prompt_ids.len -| 2;
    var peers: usize = 0;
    for (active) |item| {
        const r = item orelse continue;
        if (producer == r or !r.allow_sibling or r.decode_start_ns != 0 or
            r.prefill_offset != r.prefix_matched or producer.prompt_ids.len > r.prompt_ids.len + stride) continue;
        const end = @min(r.prompt_ids.len -| 1, producer.prompt_ids.len -| 2);
        var n: usize = 0;
        while (n < end and producer.prompt_ids[n] == r.prompt_ids[n]) : (n += 1) {}
        const grid = n - n % stride;
        if (grid < @max(base, stride) or grid < r.prefix_matched + sibling.min_gain) continue;
        if (base == 0 and n + stride < producer.prompt_ids.len) continue;
        if (floor == 0 or grid < floor) floor = grid;
        limit = @min(limit, n);
        peers += 1;
    }
    if (peers == 0) return base;
    const point = limit - (limit % stride) % quantum;
    if (point <= floor or point < producer.prefill_offset or point <= producer.prefix_matched) return base;
    return point;
}

// Keep FIFO admission. Consider only existing idle slots and the next
// seven requests. Never assign live bytes on the strength of a token match.
// A displaced snap is borrowed later via the normal validated sibling copy.
pub fn pick(cache: *const pref.PrefixCache, mask: []const bool, req: anytype, queue: anytype) pref.PrefixMatch {
    const original = cache.findBestIdle(mask, req.prompt_ids).?;
    if (mask.len != lanes or original.kind == .live) return original;
    const src = &cache.slots[original.slot];
    if (original.matched > 0 and (!req.allow_sibling or original.matched < sibling.min_gain or
        !src.snap_valid or src.snap.pos != src.snap_tokens.items.len or
        original.matched >= src.snap.pos or original.matched == pref.beforeThinkEnd(src.snap_tokens.items) or
        src.snap.pos - original.matched <= 512 or src.saved(original.matched) == null)) return original;

    var cost: [lanes]usize = @splat(0);
    var newest: u64 = 0;
    for (cache.slots) |sp| newest = @max(newest, sp.last_used);
    for (queue[0..@min(queue.len, lanes - 1)]) |next| {
        if (next.prompt_ids.len < sibling.min_gain) continue;
        const best = cache.findBestIdle(mask, next.prompt_ids) orelse continue;
        if (best.matched < sibling.min_gain) continue;
        // A long tool continuation or exact retry has a unique owner.
        if (best.kind == .live or best.matched == next.prompt_ids.len or
            best.common + 512 >= cache.slots[best.slot].snap_tokens.items.len)
            cost[best.slot] = @max(cost[best.slot], best.matched);
    }
    // A branching hit should not consume a much longer history if a
    // transient or empty destination can borrow the same checkpoint.
    if (original.matched > 0 and newest -| src.last_used < lanes and
        src.snap.pos > cache.idle_limit and src.snap.pos - original.matched >= sibling.min_gain)
        cost[original.slot] = @max(cost[original.slot], src.snap.pos - original.matched);
    if (cost[original.slot] == 0) return original;
    var choice = original;
    var penalty = cost[original.slot];
    for (mask, 0..) |idle, sl| {
        if (!idle or sl == original.slot or cost[sl] >= penalty) continue;
        const sp = &cache.slots[sl];
        const len = @max(sp.live_tokens.items.len, if (sp.snap_valid) sp.snap.pos else 0);
        const loss = cost[sl] + if (len >= sibling.min_gain and newest -| sp.last_used < lanes) len else 0;
        if (loss >= penalty) continue;
        var only: [lanes]bool = @splat(false);
        only[sl] = true;
        const alt = cache.findBestIdle(&only, req.prompt_ids) orelse continue;
        if (alt.matched < original.matched and alt.matched + sibling.min_gain > original.matched) continue;
        choice = alt;
        penalty = loss;
    }
    return choice;
}

test "slices are shared only up to the shortest matching prefix" {
    const R = struct { prompt_ids: []const u32, allow_sibling: bool = true, decode_start_ns: usize = 0, prefill_offset: usize = 0, prefix_matched: usize = 0 };
    const a: [42110]u32 = @splat(77);
    var b = a;
    b[41100] = 5;
    var producer = R{ .prompt_ids = &a, .prefill_offset = 2048 };
    var consumer = R{ .prompt_ids = &b };
    const group = [_]?*R{ &producer, null, &consumer };
    try std.testing.expectEqual(@as(usize, 39936), refine(&producer, &group, 7168, 2048, 0));
    try std.testing.expect(validPin(39936, 7168, true));
    try std.testing.expect(!validPin(39936, 7168, false));
    try std.testing.expect(!validPin(39937, 7168, true));
    try std.testing.expectEqual(@as(usize, 0), refine(&producer, &group, 7168, 1024, 0));
    consumer.allow_sibling = false;
    try std.testing.expectEqual(@as(usize, 0), refine(&producer, &group, 7168, 2048, 0));
}

test "a cold head leaves an idle continuation intact without stealing active slots" {
    const R = struct { prompt_ids: []const u32, allow_sibling: bool = true };
    var slots: [lanes]pref.SlotPrefix = @splat(.{});
    const tokens: [8192]u32 = @splat(18);
    const a = std.testing.allocator;
    defer slots[0].snap_tokens.deinit(a);
    try slots[0].snap_tokens.appendSlice(a, &tokens);
    slots[0].snap_valid = true;
    slots[0].snap.pos = tokens.len;
    slots[1].last_used = 1;
    defer slots[1].live_tokens.deinit(a);
    try slots[1].live_tokens.appendSlice(a, tokens[0..8]);
    var cache = pref.PrefixCache{ .slots = &slots, .exact_prompt = true };
    const cold = R{ .prompt_ids = &.{99} };
    const continuation = R{ .prompt_ids = &tokens };
    const queue = [_]*const R{&continuation};
    var mask = [_]bool{ true, true, false, false, false, false, false, false };
    try std.testing.expectEqual(@as(usize, 0), cache.findBestIdle(&mask, cold.prompt_ids).?.slot);
    try std.testing.expectEqual(@as(usize, 1), pick(&cache, &mask, &cold, &queue).slot);
    try std.testing.expectEqual(tokens.len, pick(&cache, &mask, &continuation, &queue).matched);
    mask[1] = false;
    try std.testing.expectEqual(@as(usize, 0), pick(&cache, &mask, &cold, &queue).slot);
}

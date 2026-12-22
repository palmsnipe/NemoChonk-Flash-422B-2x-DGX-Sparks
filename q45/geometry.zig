const std = @import("std");
const Pool = @import("kv_pool.zig").KvPool;
const plan = @import("tp_plan.zig");
const expect = std.testing.expect;

test "sharded Q45 has four disjoint fixed slots with 1M addresses per slot" {
    const ctx = 1_048_576;
    const pool = try Pool.init(false, ctx, 4);
    const busy = [_]u32{ ctx, ctx, ctx, ctx };
    try expect(pool.poolTokens() == 4 * ctx);
    try expect(pool.canAdmit(busy, ctx));
    try expect(!pool.canAdmit(busy, ctx + 1));
    for (0..4) |slot| {
        try expect(pool.slotBase(slot) == slot * ctx);
        try expect(pool.slotCap(slot) == ctx);
        try expect(pool.slotArg(@intCast(slot)) == @as(i32, @intCast(slot)));
        try expect(pool.slotBase(slot) + pool.slotCap(slot) == (slot + 1) * ctx);
    }
}

test "each sparse attention pool has exactly one owner" {
    for (0..12) |i| try expect(plan.ownsPool(true, 0, i) != plan.ownsPool(true, 1, i));
    for (0..2) |rank| try expect(plan.localPools(true, @intCast(rank), 12) == 6);
}

test "eight fixed sharded slots have independent addresses and bounded capacities" {
    for ([_]u32{ 393216, 524288 }) |ctx| {
        const pool = try Pool.init(false, ctx, 8);
        try expect(pool.poolTokens() == 8 * ctx);
        for (0..8) |slot| {
            try expect(pool.slotArg(@intCast(slot)) == @as(i32, @intCast(slot)));
            try expect(pool.slotCap(slot) == ctx);
            try expect(pool.slotBase(slot) == slot * ctx);
            try expect(pool.slotBase(slot) + pool.slotCap(slot) == (slot + 1) * ctx);
        }
        try std.testing.expectError(error.InvalidSlotCount, Pool.init(true, ctx, 8));
        try std.testing.expectError(error.InvalidSlotCount, Pool.init(false, ctx, 9));
    }
}

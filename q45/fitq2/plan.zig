// Compute the same sharded TP2 allocation as the Q45 engine, with the real local manifest.
const std = @import("std");
const config = @import("config.zig");
const plan = @import("tp_plan.zig");
const types = @import("cuda_types.zig");
const gib: u64 = 1 << 30;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    var args = try init.minimal.args.iterateAllocator(a);
    _ = args.next();
    const dir = args.next() orelse return error.MissingDir;
    const manifest = args.next() orelse return error.MissingManifest;
    const rank = try std.fmt.parseInt(u32, args.next() orelse return error.MissingRank, 10);
    const tp = plan.TpConfig{ .size = 2, .rank = rank };
    var cfg = try config.Config.load(init.io, a, dir);
    try tp.validate(&cfg);
    const scan = try types.scanIndexOrManifest(a, init.io, dir, manifest, null, &cfg, tp);
    if (scan.anyExl3() or !scan.has_dsa_indexer or scan.mtp_compatible) return error.BadFitqManifest;
    if (!std.mem.eql(u8, args.next() orelse "", "8") or !std.mem.eql(u8, args.next() orelse "", "0")) return error.BadFitqSlots;
    const profile = plan.WeightProfile{
        .fitq2 = true,
        .fp8_reduce = true,
        .kv_shard = true,
        .prefill_stage = true,
        .shared_kv = false,
        .prefix_stride = 4096,
        .astra = .{ .rows = 4096, .tile = 64, .cache = 0, .overlap = 0, .split_dsa = 1 },
        .w1 = scan.layer_w1_exl3_k,
        .w2 = scan.layer_w2_exl3,
        .trunk_exl3 = false,
    };
    try profile.astra.validate(0, 2, true, false);
    const b = plan.estimateRankMemoryProfile(&cfg, tp, 524288, 8, false, false, profile.astra.capacity(), 121 * gib, 10 * gib, profile);
    std.debug.print("524288 4096 0 {d} {d}\n", .{ (b.total_bytes + 1023) / 1024, (b.kv_bytes + 1023) / 1024 });
}

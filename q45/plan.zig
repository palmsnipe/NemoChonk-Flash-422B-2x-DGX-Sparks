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
    if (!scan.anyExl3() or !scan.has_dsa_indexer or !scan.mtp_compatible or !scan.mtp_has_dsa_indexer) return error.IncompleteManifest;
    const slots = if (args.next()) |s| try std.fmt.parseInt(u32, s, 10) else 4;
    if (slots != 4 and slots != 8) return error.InvalidSlotCount;
    const idle = if (args.next()) |flag| std.mem.eql(u8, flag, "1") else false;
    for ([_]u32{1048576, 786432, 524288, 393216}) |ctx| {
        if ((slots == 8 and ctx > 524288) or (slots == 4 and ctx < 524288)) continue;
        for ([_]u16{6144, 7168, 8192, 12256}) |chunk| {
            for ([_]u8{2, 3, 4, 5, 6, 8, 10, 12, 13}) |cache| {
                const profile = plan.WeightProfile{
                    .fp8_reduce = true, .idle_cache = idle, .kv_shard = true,
                    .prefill_stage = true, .shared_kv = false, .prefix_stride = chunk,
                    .astra = .{ .rows = chunk, .tile = 64, .cache = cache, .overlap = 3, .split_dsa = 1 },
                    .w1 = scan.layer_w1_exl3_k, .w2 = scan.layer_w2_exl3,
                    .mtp_k = scan.mtp_w1_exl3_k, .mtp_w2 = scan.mtp_w2_exl3,
                    .trunk_exl3 = scan.has_exl3_trunk, .exl3_prefill_dequant = true,
                };
                try profile.astra.validate(1, 2, true, false);
                const b = plan.estimateRankMemoryProfile(&cfg, tp, ctx, slots, true, true, profile.astra.capacity(), 121*gib, 10*gib, profile);
                std.debug.print("{d} {d} {d} {d} {d}\n", .{ctx,chunk,profile.astra.cacheBytes()>>20,(b.total_bytes+1023)/1024,(b.kv_bytes+1023)/1024});
            }
        }
    }
}

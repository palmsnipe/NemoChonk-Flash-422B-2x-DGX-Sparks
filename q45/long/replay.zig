//! Replay only the grid needed by the current positions (TensorFold PR #11449).
//! Q45 uses grid strides of 256, and the score kernels guard the causal tail.
//! CUDA kernel parameter arrays belong to their live source nodes.
const std = @import("std");
const api = @import("cuda_api.zig");
const Node = *anyopaque;
const Exec = api.CUgraphExec;
const Graph = api.CUgraph;
const Driver = struct {
    cuGraphGetNodes: *const fn (Graph, ?[*]Node, *usize) callconv(.c) c_int,
    cuGraphNodeGetType: *const fn (Node, *c_int) callconv(.c) c_int,
    cuGraphKernelNodeGetParams_v2: *const fn (Node, *Params) callconv(.c) c_int,
    cuGraphExecKernelNodeSetParams_v2: *const fn (Exec, Node, *const Params) callconv(.c) c_int,
    cuGraphDestroyNode: *const fn (Node) callconv(.c) c_int,
    cuGraphNodeSetEnabled: *const fn (Exec, Node, c_uint) callconv(.c) c_int,

    fn load(c: *api.Cuda) !Driver {
        var d: Driver = undefined;
        d.cuGraphGetNodes = c.lib.lookup(@TypeOf(d.cuGraphGetNodes), "cuGraphGetNodes") orelse return error.MissingCudaSymbol;
        d.cuGraphNodeGetType = c.lib.lookup(@TypeOf(d.cuGraphNodeGetType), "cuGraphNodeGetType") orelse return error.MissingCudaSymbol;
        d.cuGraphKernelNodeGetParams_v2 = c.lib.lookup(@TypeOf(d.cuGraphKernelNodeGetParams_v2), "cuGraphKernelNodeGetParams_v2") orelse return error.MissingCudaSymbol;
        d.cuGraphExecKernelNodeSetParams_v2 = c.lib.lookup(@TypeOf(d.cuGraphExecKernelNodeSetParams_v2), "cuGraphExecKernelNodeSetParams_v2") orelse return error.MissingCudaSymbol;
        d.cuGraphDestroyNode = c.lib.lookup(@TypeOf(d.cuGraphDestroyNode), "cuGraphDestroyNode") orelse return error.MissingCudaSymbol;
        d.cuGraphNodeSetEnabled = c.lib.lookup(@TypeOf(d.cuGraphNodeSetEnabled), "cuGraphNodeSetEnabled") orelse return error.MissingCudaSymbol;
        return d;
    }
};
const Params = extern struct {
    func: api.CUfunction,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    smem: u32,
    params: ?*anyopaque,
    extra: ?*anyopaque,
    kern: ?*anyopaque,
    ctx: ?*anyopaque,
};
comptime {
    if (@sizeOf(Params) != 72) @compileError("CUDA_KERNEL_NODE_PARAMS_v2");
}
const Entry = struct { node: Node, score: bool };
const Held = struct { graph: Graph, exec: Exec, nodes: []Entry, gx: u32 = 512, chunks: bool = true };

fn grid(length: u32) u32 {
    // Bucket changes amortize driver updates over many generated tokens.
    var blocks: u32 = 16;
    while (blocks < 512 and blocks * 256 < length) blocks *= 2;
    return blocks;
}

pub const Replay = struct {
    mode: u8 = 0, // bit 0: partitioned Top-K, bit 1: bounded grid
    capturing: bool = false,
    driver: Driver = undefined,
    items: std.ArrayList(Held) = .empty,

    pub fn init(e: anytype, mode: u8) !void {
        e.replay.mode = mode;
        if (mode != 0) e.replay.driver = try Driver.load(&e.cuda);
    }
    pub fn deinit(e: anytype) void {
        for (e.replay.items.items) |h| {
            _ = e.cuda.cuGraphDestroy(h.graph);
            e.a.free(h.nodes);
        }
        e.replay.items.deinit(e.a);
    }

    // Takes ownership on entry. After instantiation only parameter handles
    // survive in the source graph. The executable retains the entire DAG.
    pub fn instantiate(e: anytype, graph: Graph) !Exec {
        const r = &e.replay;
        var owned = true;
        defer if (owned) {
            _ = e.cuda.cuGraphDestroy(graph);
        };
        var exec: Exec = undefined;
        try api.check(e.cuda.cuGraphInstantiateWithFlags(&exec, graph, 0));
        errdefer _ = e.cuda.cuGraphExecDestroy(exec);
        if (r.mode == 0) return exec;
        var n: usize = 0;
        const d = &r.driver;
        try api.check(d.cuGraphGetNodes(graph, null, &n));
        const nodes = try e.a.alloc(Node, n);
        defer e.a.free(nodes);
        try api.check(d.cuGraphGetNodes(graph, nodes.ptr, &n));
        var keep: std.ArrayList(Entry) = .empty;
        defer keep.deinit(e.a);
        for (nodes[0..n]) |node| {
            var ty: c_int = undefined;
            try api.check(d.cuGraphNodeGetType(node, &ty));
            if (ty == 0) {
                var p: Params = undefined;
                try api.check(d.cuGraphKernelNodeGetParams_v2(node, &p));
                const score = (r.mode & 2) != 0 and (p.func == e.k.dsa_index_score_fp8 or
                    p.func == e.k.dsa_index_score_fp8_nq2 or p.func == e.k.dsa_index_score_fp8_nq4);
                const aux = p.func == e.k.lc_count or p.func == e.k.lc_cut or p.func == e.k.lc_pack;
                if (score or aux) {
                    try keep.append(e.a, .{ .node = node, .score = score });
                    continue;
                }
            }
            try api.check(d.cuGraphDestroyNode(node));
        }
        if (keep.items.len > 0) {
            const list = try keep.toOwnedSlice(e.a);
            errdefer e.a.free(list);
            try r.items.append(e.a, .{ .graph = graph, .exec = exec, .nodes = list });
            owned = false;
        }
        return exec;
    }

    pub fn launch(e: anytype, exec: Exec, length: u32) !void {
        const r = &e.replay;
        for (r.items.items) |*h| {
            if (h.exec != exec) continue;
            const gx = grid(length);
            const active = if (e.trial & 1 != 0) length > 8192 else length >= 65536;
            if (gx == h.gx and active == h.chunks) break;
            for (h.nodes) |entry| {
                if (entry.score) {
                    if (gx == h.gx) continue;
                    var p: Params = undefined;
                    try api.check(r.driver.cuGraphKernelNodeGetParams_v2(entry.node, &p));
                    p.gx = gx;
                    try api.check(r.driver.cuGraphExecKernelNodeSetParams_v2(exec, entry.node, &p));
                } else if (active != h.chunks) {
                    try api.check(r.driver.cuGraphNodeSetEnabled(exec, entry.node, @intFromBool(active)));
                }
            }
            h.gx = gx;
            h.chunks = active;
            break;
        }
        try api.check(e.cuda.cuGraphLaunch(exec, e.stream));
    }
};

test "causal grid covers boundaries, with grid stride after 128K" {
    for ([_]u32{ 2049, 4096, 4097, 65536, 65537, 131072, 524288 }) |n| {
        try std.testing.expect(grid(n) * 256 >= @min(n, 131072));
        try std.testing.expect(grid(n) <= 512);
    }
}

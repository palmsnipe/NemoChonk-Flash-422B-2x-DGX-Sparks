// Modified 2026-12-26 for Q45. Retained only the standalone policy,
// top-probabilities signal and state machine. Copyright 2026 TensorFold contributors.
// Apache-2.0. Source: ashhart/TensorFold caafcb1f, zig/src/core/lanes/entropy_depth.zig
//! Strictly exact speculative draft-depth governor driven by target entropy and decision-fork concentration.
const std = @import("std");

/// Instantaneous concentration regime classified by the governor on each verified target step.
pub const Regime = enum(u8) {
    neutral,
    calm,
    bimodal_fork,
    high_entropy,
    fail_closed,
};

/// Tunable thresholds and hysteresis bounds for deterministic proposal-depth governance.
pub const Policy = struct {
    stretch_entropy_bits: f32 = 0.45,
    throttle_entropy_bits: f32 = 1.35,
    stretch_margin: f32 = 0.70,
    fork_margin: f32 = 0.15,
    fork_second_min: f32 = 0.25,
    stretch_streak: u8 = 2,
    recover_streak: u8 = 3,
    neutral_cooldown: u8 = 3,
    ema_alpha: f32 = 0.50,

    pub fn isValid(p: Policy) bool {
        if (!std.math.isFinite(p.stretch_entropy_bits) or p.stretch_entropy_bits < 0.0) return false;
        if (!std.math.isFinite(p.throttle_entropy_bits) or p.throttle_entropy_bits <= p.stretch_entropy_bits) {
            return false;
        }
        if (!std.math.isFinite(p.stretch_margin) or p.stretch_margin < 0.0 or p.stretch_margin > 1.0) return false;
        if (!std.math.isFinite(p.fork_margin) or p.fork_margin < 0.0 or p.fork_margin > 1.0) return false;
        if (!std.math.isFinite(p.fork_second_min) or p.fork_second_min <= 0.0 or p.fork_second_min > 0.5) return false;
        if (!std.math.isFinite(p.ema_alpha) or p.ema_alpha <= 0.0 or p.ema_alpha > 1.0) return false;
        return true;
    }
};

/// Concentration summary extracted from already-computed target probabilities or logits without extra forwards.
pub const Signal = struct {
    top1: f32 = 0.0,
    top2: f32 = 0.0,
    margin: f32 = 0.0,
    entropy_bits: f32 = 0.0,
    valid: bool = false,

    pub fn invalid() Signal {
        return .{};
    }

    pub fn isBimodalFork(s: Signal, p: Policy) bool {
        return s.valid and s.top2 >= p.fork_second_min and s.margin <= p.fork_margin;
    }

    /// Build a concentration signal from top-k or full target probabilities; degenerate inputs fail closed.
    pub fn fromTopProbs(probs: []const f32) Signal {
        if (probs.len == 0) return invalid();
        var top: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        var filled: usize = 0;
        var total: f64 = 0.0;
        for (probs) |raw| {
            if (!std.math.isFinite(raw) or raw < 0.0 or raw > 1.0001) return invalid();
            const p: f64 = @min(@as(f64, raw), 1.0);
            total += p;
            if (filled < 4 or p > top[3]) {
                var at = @min(filled, 3);
                while (at > 0 and p > top[at - 1]) : (at -= 1) {
                    top[at] = top[at - 1];
                }
                top[at] = p;
                if (filled < 4) filled += 1;
            }
        }
        if (!std.math.isFinite(total) or total <= 1e-6 or total > 1.001) return invalid();

        var sum_top: f64 = 0.0;
        var entropy: f64 = 0.0;
        for (0..filled) |i| {
            const p = top[i];
            sum_top += p;
            if (p > 0.0) entropy -= p * std.math.log2(p);
        }
        const tail = @max(0.0, 1.0 - sum_top);
        const last = top[filled - 1];
        if (tail > 1e-9) {
            const bound = if (last > 0.0) @min(tail, last) else tail;
            if (bound > 0.0) entropy -= tail * std.math.log2(bound);
        }
        if (!std.math.isFinite(entropy) or entropy < 0.0) return invalid();

        const top1 = top[0];
        const top2 = if (probs.len >= 2) top[1] else @min(top1, tail);
        const margin = @max(0.0, top1 - top2);
        return .{
            .top1 = @floatCast(top1),
            .top2 = @floatCast(top2),
            .margin = @floatCast(margin),
            .entropy_bits = @floatCast(entropy),
            .valid = true,
        };
    }
};
/// Per-stream deterministic proposal-depth state machine; modulates draft depth K only (0-ULP exact target).
pub const Governor = struct {
    policy: Policy = .{},
    min_k: u32 = 1,
    max_k: u32 = 8,
    baseline_k: u32 = 2,
    current_k: u32 = 2,
    ema_entropy: f32 = 0.0,
    ema_initialized: bool = false,
    calm_streak: u8 = 0,
    neutral_streak: u8 = 0,
    in_recovery: bool = false,
    has_observed: bool = false,
    last_regime: Regime = .neutral,
    observations: u64 = 0,
    stretches: u64 = 0,
    fork_throttles: u64 = 0,
    entropy_throttles: u64 = 0,
    fail_closed_events: u64 = 0,

    pub fn init(min_k: u32, max_k: u32, baseline_k: u32, policy: Policy) Governor {
        const lo = @min(min_k, max_k);
        const hi = @max(min_k, max_k);
        const base = std.math.clamp(baseline_k, lo, hi);
        return .{
            .policy = policy,
            .min_k = lo,
            .max_k = hi,
            .baseline_k = base,
            .current_k = base,
        };
    }

    pub fn reset(g: *Governor) void {
        g.current_k = g.baseline_k;
        g.ema_entropy = 0.0;
        g.ema_initialized = false;
        g.calm_streak = 0;
        g.neutral_streak = 0;
        g.in_recovery = false;
        g.has_observed = false;
        g.last_regime = .neutral;
    }

    pub fn isThrottled(g: *const Governor) bool {
        return g.has_observed and (g.in_recovery or g.last_regime == .bimodal_fork or
            g.last_regime == .high_entropy or g.last_regime == .fail_closed);
    }

    fn failClosed(g: *Governor) u32 {
        g.current_k = g.min_k;
        g.calm_streak = 0;
        g.neutral_streak = 0;
        g.in_recovery = true;
        g.ema_initialized = false;
        g.ema_entropy = 0.0;
        g.last_regime = .fail_closed;
        g.fail_closed_events += 1;
        return g.current_k;
    }

    /// Update proposal depth K from one verified target signal with deterministic tie-breaking and hysteresis.
    pub fn observe(g: *Governor, sig: Signal) u32 {
        g.observations += 1;
        g.has_observed = true;
        const bad_sig = !sig.valid or !std.math.isFinite(sig.entropy_bits) or
            !std.math.isFinite(sig.margin) or !std.math.isFinite(sig.top1) or !std.math.isFinite(sig.top2);
        const bad_state = !g.policy.isValid() or (g.ema_initialized and !std.math.isFinite(g.ema_entropy));
        if (bad_sig or bad_state) return g.failClosed();

        const alpha = g.policy.ema_alpha;
        const next_ema = if (g.ema_initialized)
            alpha * sig.entropy_bits + (1.0 - alpha) * g.ema_entropy
        else
            sig.entropy_bits;
        if (!std.math.isFinite(next_ema) or next_ema < 0.0) return g.failClosed();
        g.ema_entropy = next_ema;
        g.ema_initialized = true;

        if (sig.isBimodalFork(g.policy)) {
            g.current_k = g.min_k;
            g.calm_streak = 0;
            g.neutral_streak = 0;
            g.in_recovery = true;
            g.last_regime = .bimodal_fork;
            g.fork_throttles += 1;
            return g.current_k;
        }

        if (sig.entropy_bits >= g.policy.throttle_entropy_bits) {
            g.current_k = g.min_k;
            g.calm_streak = 0;
            g.neutral_streak = 0;
            g.in_recovery = true;
            g.last_regime = .high_entropy;
            g.entropy_throttles += 1;
            return g.current_k;
        }

        if (sig.entropy_bits <= g.policy.stretch_entropy_bits and sig.margin >= g.policy.stretch_margin) {
            g.neutral_streak = 0;
            g.last_regime = .calm;
            g.calm_streak = g.calm_streak +| 1;
            const need: u8 = if (g.in_recovery)
                @max(@as(u8, 1), g.policy.recover_streak)
            else
                @max(@as(u8, 1), g.policy.stretch_streak);
            if (g.calm_streak >= need and g.ema_entropy <= g.policy.stretch_entropy_bits) {
                g.calm_streak = 0;
                g.in_recovery = false;
                if (g.current_k < g.max_k) {
                    g.current_k += 1;
                    g.stretches += 1;
                }
            }
            return g.current_k;
        }

        g.calm_streak = 0;
        g.last_regime = .neutral;
        const mid_entropy = 0.5 * (g.policy.stretch_entropy_bits + g.policy.throttle_entropy_bits);
        if (g.current_k > g.baseline_k and g.ema_entropy >= mid_entropy) {
            g.neutral_streak = g.neutral_streak +| 1;
            if (g.neutral_streak >= @max(@as(u8, 1), g.policy.neutral_cooldown)) {
                g.neutral_streak = 0;
                g.current_k -= 1;
            }
        } else {
            g.neutral_streak = 0;
        }
        return g.current_k;
    }

    pub fn governDepth(g: *const Governor, max_allowed: u32) u32 {
        const chosen = if (g.has_observed) g.current_k else g.baseline_k;
        return @min(chosen, max_allowed);
    }
};

test "the entropy governor respects capacity and throttles invalid and uncertain rows" {
    var g = Governor.init(1, 2, 2, .{});
    try std.testing.expectEqual(2, g.governDepth(2));
    try std.testing.expectEqual(1, g.governDepth(1));
    try std.testing.expectEqual(1, g.observe(Signal.fromTopProbs(&.{ 0.5, 0.5, 0, 0 })));
    try std.testing.expectEqual(Regime.bimodal_fork, g.last_regime);
    for (0..10) |_| _ = g.observe(Signal.fromTopProbs(&.{ 1, 0, 0, 0 }));
    try std.testing.expectEqual(2, g.governDepth(2));
    try std.testing.expectEqual(1, g.observe(Signal.fromTopProbs(&.{ 0.25, 0.25, 0.25, 0.25 })));
    try std.testing.expectEqual(1, g.observe(Signal.invalid()));
}

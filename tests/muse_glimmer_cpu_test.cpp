#include "config.hpp"
#include "dflash.hpp"
#include "kv_q8.hpp"
#include <rdna4/plan.hpp>
#include <rdna4/runtime/tp2_graph.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        ++g_failed; \
    } \
} while (0)

rdna4::WeightIndex fake_muse_index() {
    rdna4::WeightIndex w;
    w.model.architecture = "muse-glimmer";
    w.model.layers = 52;
    w.model.hidden = 6656;
    w.model.experts = 0;
    w.model.active = 0;
    w.bytes = 15684000000ull; // ~14.61 GiB Q4_K_XL
    // The planner leaves the embeddings of the file, Q4_K here, in host RAM.
    w.tensors.push_back({"token_embd.weight", 0, 0, {6656, 202048}, 12, 202048ull * 6656 / 256 * 144});
    return w;
}

rdna4::HardwareProfile make_single_9070_headless() {
    rdna4::HardwareProfile h;
    h.threads = 16;
    h.total_ram = 64ull << 30;
    h.available_ram = 50ull << 30;
    rdna4::GpuInfo g;
    g.hip_ordinal = 0;
    g.name = "AMD Radeon RX 9070 XT";
    g.arch = "gfx1201";
    g.vram_total = 16304 * rdna4::MiB;
    g.vram_free = 16150 * rdna4::MiB;
    g.wddm_known = true;
    g.wddm_budget = 15800 * rdna4::MiB;
    g.wddm_usage = 64 * rdna4::MiB;
    g.display_known = true;
    g.drives_display = false;
    h.gpus.push_back(g);
    return h;
}

rdna4::HardwareProfile make_dual_9070_9060() {
    rdna4::HardwareProfile h = make_single_9070_headless();
    h.gpus[0].hip_ordinal = 1;
    rdna4::GpuInfo g0;
    g0.hip_ordinal = 0;
    g0.name = "AMD Radeon RX 9060 XT";
    g0.arch = "gfx1200";
    g0.vram_total = 16304 * rdna4::MiB;
    g0.vram_free = 15800 * rdna4::MiB;
    g0.wddm_known = true;
    g0.wddm_budget = 15419 * rdna4::MiB;
    g0.wddm_usage = 900 * rdna4::MiB;
    g0.display_known = true;
    g0.drives_display = true;
    h.gpus.insert(h.gpus.begin(), g0);
    return h;
}

void test_config_and_sharding() {
    mg::MuseConfig cfg;
    cfg.is_swa.resize(52);
    for (int i = 0; i < 52; ++i) cfg.is_swa[i] = ((i + 1) % 4 != 0) ? 1 : 0;
    CHECK(cfg.n_swa_layers() == 39);
    CHECK(cfg.n_global_layers() == 13);
    // SWA layers use RoPE; Global layers (3, 7, ..., 51) are NoPE
    CHECK(cfg.is_swa_layer(0) && cfg.uses_rope(0));
    CHECK(!cfg.is_swa_layer(3) && !cfg.uses_rope(3));
    CHECK(!cfg.is_swa_layer(51) && !cfg.uses_rope(51));
    CHECK(cfg.kv_cap(0, 8192, 1) == 2056); // verify slack
    CHECK(cfg.kv_cap(0, 8192, 512) == 2560);
    CHECK(cfg.kv_cap(0, 2300, 512) == 2300);
    CHECK(cfg.kv_cap(3, 8192, 512) == 8192);
    // A chunk [p0, p0 + M) is stored before its rows attend: none of its slots may hold a key its first row reads.
    for (int32_t chunk : {1, 8, 64, 512}) {
        const int32_t cap = cfg.kv_cap(0, 262144, chunk), p0 = 10000;
        bool clobbered = false;
        for (int32_t k = p0 - cfg.swa_window + 1; k < p0; ++k)
            for (int32_t w = p0; w < p0 + chunk; ++w) clobbered |= k % cap == w % cap;
        CHECK(!clobbered);
    }

    const auto single = mg::MuseTPPlan::make_single(cfg);
    CHECK(single.n_ranks == 1);
    CHECK(single.rank[0].q_head_count == 32);
    CHECK(single.rank[0].ff_count == 19968);
    CHECK(single.rank[0].vocab_count == 202048);

    const auto tp2 = mg::MuseTPPlan::make_tp2(cfg, 1.0 / 3.0);
    CHECK(tp2.n_ranks == 2);
    CHECK(tp2.rank[0].q_head_count + tp2.rank[1].q_head_count == 32);
    // Attention is balanced separately from the FFN (K/V replicated on both ranks): 8 / 24 heads at ratio 1/3.
    CHECK(tp2.rank[0].q_head_count == 8 && tp2.rank[1].q_head_count == 24);
    CHECK(tp2.rank[1].q_head_start == 8);
    CHECK(tp2.rank[0].ff_count == 6400 && tp2.rank[1].ff_start == 6400);
    CHECK(tp2.rank[0].vocab_count == 64000);
    // Every Q and FFN shard must be an exact multiple of 256 for Q4_K column slicing
    CHECK(((tp2.rank[0].q_head_count * 128) % 256) == 0);
    CHECK(((tp2.rank[1].q_head_count * 128) % 256) == 0);
    CHECK((tp2.rank[0].ff_count % 256) == 0 && (tp2.rank[1].ff_count % 256) == 0);
    CHECK(tp2.rank[0].ff_count + tp2.rank[1].ff_count == 19968);
    CHECK(tp2.rank[0].vocab_count + tp2.rank[1].vocab_count == 202048);
    CHECK(tp2.rank[0].vocab_start == 0 && tp2.rank[1].vocab_start == tp2.rank[0].vocab_count);
}

void test_independent_tp2_split() {
    mg::MuseConfig cfg;
    cfg.is_swa.assign(52, 1);

    // Balance model: h0 = ratio * H - (1 - 2 * ratio) * 0.16 * H.
    CHECK(std::fabs(mg::MuseTPPlan::balanced_q_heads0(cfg, 1.0 / 3.0) - 8.96) < 1e-6);
    CHECK(std::fabs(mg::MuseTPPlan::balanced_q_heads0(cfg, 0.5) - 16.0) < 1e-9);

    // Symmetric GPUs keep the symmetric split for attention.
    const auto sym = mg::MuseTPPlan::make_tp2(cfg, 0.5);
    CHECK(sym.rank[0].q_head_count == 16 && sym.rank[1].q_head_count == 16);

    // Overrides (MOFU_MUSE_Q_HEADS0 / MOFU_MUSE_FF0) are taken when valid ...
    const auto ov = mg::MuseTPPlan::make_tp2(cfg, 1.0 / 3.0, 10, 6656);
    CHECK(ov.rank[0].q_head_count == 10 && ov.rank[1].q_head_start == 10 && ov.rank[1].q_head_count == 22);
    CHECK(ov.rank[0].ff_count == 6656 && ov.rank[1].ff_start == 6656 && ov.rank[1].ff_count == 19968 - 6656);
    const auto ov2 = mg::MuseTPPlan::make_tp2(cfg, 1.0 / 3.0, 0, 6912);
    CHECK(ov2.rank[0].q_head_count == 8 && ov2.rank[0].ff_count == 6912);

    // ... and ignored when they break the 256-column Q4_K shard rule (odd heads, non-256 ff).
    CHECK(!mg::MuseTPPlan::valid_q_heads0(cfg, 9));
    CHECK(!mg::MuseTPPlan::valid_q_heads0(cfg, 0) && !mg::MuseTPPlan::valid_q_heads0(cfg, 32));
    CHECK(mg::MuseTPPlan::valid_q_heads0(cfg, 2) && mg::MuseTPPlan::valid_q_heads0(cfg, 30));
    CHECK(!mg::MuseTPPlan::valid_ff0(cfg, 6500) && !mg::MuseTPPlan::valid_ff0(cfg, 19968));
    const auto bad = mg::MuseTPPlan::make_tp2(cfg, 1.0 / 3.0, 9, 6500);
    CHECK(bad.rank[0].q_head_count == 8 && bad.rank[0].ff_count == 6400);

    // Every valid even split keeps wo / FFN shards on 256-element superblocks and covers the model exactly.
    for (int32_t q0 = 2; q0 <= 30; q0 += 2) {
        const auto p = mg::MuseTPPlan::make_tp2(cfg, 1.0 / 3.0, q0, 0);
        CHECK(p.rank[0].q_head_count == q0);
        CHECK(((p.rank[0].q_head_count * cfg.head_dim) % 256) == 0);
        CHECK(((p.rank[1].q_head_start * cfg.head_dim) % 256) == 0);
        CHECK(p.rank[0].q_head_count + p.rank[1].q_head_count == cfg.n_head);
    }
}

void test_planner() {
    const auto w = fake_muse_index();
    CHECK(rdna4::identify(w.model) == "muse-glimmer-30b");

    // 1. Headless single 16GB RX 9070 XT at 4K context -> fits single GPU!
    {
        const auto h = make_single_9070_headless();
        rdna4::UserRequest u;
        u.context = 4096;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.family == "muse-glimmer-30b");
        CHECK(p.runnable);
        CHECK(p.shortfall == 0);
        const auto& mp = std::get<rdna4::MusePlan>(p.backend);
        CHECK(!mp.tp2 && mp.dev_large == 0 && mp.dev_small == -1);
    }

    // 2a. Display-driving single 16GB GPU without DXGI telemetry (3 GiB fallback reserve) -> clean shortfall rejection!
    {
        auto h = make_single_9070_headless();
        h.gpus[0].drives_display = true;
        h.gpus[0].wddm_known = false;
        rdna4::UserRequest u;
        u.context = 4096;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(!p.runnable);
        CHECK(p.shortfall > 0);
    }

    // 2b. Display-driving single 16GB GPU WITH DXGI telemetry (1 GiB display headroom) -> fits!
    {
        auto h = make_single_9070_headless();
        h.gpus[0].drives_display = true;
        rdna4::UserRequest u;
        u.context = 4096;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.runnable);
        CHECK(p.shortfall == 0);
    }

    // 3. Dual 9070 XT + 9060 XT -> asymmetric TP2!
    {
        const auto h = make_dual_9070_9060();
        rdna4::UserRequest u;
        u.context = 8192;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.runnable);
        CHECK(p.shortfall == 0);
        const auto& mp = std::get<rdna4::MusePlan>(p.backend);
        CHECK(mp.tp2 && mp.dev_large == 1 && mp.dev_small == 0);
    }
}

void test_math_formulas() {
    // Verify logit_scale + tanh softcap formula matches muse-glimmer.cpp:173-179
    const float logit_scale = 0.1961161345243454f;
    const float softcap = 20.0f;
    const float raw = 150.0f;
    const float scaled = raw * logit_scale;
    const float capped = softcap * std::tanh(scaled / softcap);
    CHECK(std::fabs(capped - 17.99487f) < 1e-4f);
}

// ---------------------------------------------------------------------------------------------
// Shared TP2 runtime primitives (include/rdna4/runtime/tp2_graph.hpp)
// ---------------------------------------------------------------------------------------------

void test_rank_pool_multi_iteration() {
    std::array<std::thread::id, 2> start_ids{};
    std::array<std::atomic<int>, 2> starts{};
    rdna4::runtime::PersistentRankPool::Options o;
    o.ranks = 2;
    o.on_start = [&](int r) {
        start_ids[r] = std::this_thread::get_id();
        starts[r].fetch_add(1);
    };
    rdna4::runtime::PersistentRankPool pool(std::move(o));
    CHECK(pool.ranks() == 2);

    std::array<int, 2> count{0, 0};
    std::array<std::thread::id, 2> run_ids{};
    bool same_thread = true;
    bool rendezvous_ok = true;
    std::atomic<int> arrive{0};
    constexpr int kIters = 2000;
    for (int it = 0; it < kIters; ++it) {
        const int target = 2 * (it + 1);
        pool.run([&](int r) {
            ++count[r];
            const auto id = std::this_thread::get_id();
            if (it == 0) run_ids[r] = id;
            else if (run_ids[r] != id) same_thread = false;
            // Both ranks must be live simultaneously (TP2 AllReduce spin semantics): rendezvous barrier.
            arrive.fetch_add(1);
            const auto t0 = std::chrono::steady_clock::now();
            while (arrive.load() < target) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                    rendezvous_ok = false;
                    break;
                }
                std::this_thread::yield();
            }
        });
    }
    CHECK(count[0] == kIters && count[1] == kIters);
    CHECK(same_thread);
    CHECK(rendezvous_ok);
    CHECK(run_ids[0] != run_ids[1]);
    CHECK(run_ids[0] != std::this_thread::get_id() && run_ids[1] != std::this_thread::get_id());
    CHECK(starts[0].load() == 1 && starts[1].load() == 1);
    CHECK(start_ids[0] == run_ids[0] && start_ids[1] == run_ids[1]);
    CHECK(pool.generation() == static_cast<std::uint64_t>(kIters));

    // Idle long enough to fall through spin + yield into the blocking atomic wait, then wake again.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    std::atomic<int> woke{0};
    pool.run([&](int) { woke.fetch_add(1); });
    CHECK(woke.load() == 2);
}

void test_rank_pool_exceptions() {
    rdna4::runtime::PersistentRankPool pool(2);
    std::atomic<int> done{0};
    bool caught = false;
    try {
        pool.run([&](int r) {
            if (r == 1) throw std::runtime_error("rank1 failed");
            done.fetch_add(1);
        });
    } catch (const std::runtime_error & e) {
        caught = std::string(e.what()) == "rank1 failed";
    }
    CHECK(caught);
    CHECK(done.load() == 1); // rank 0 still completed before run() returned

    // Both ranks throw -> lowest rank's exception is rethrown.
    std::string which;
    try {
        pool.run([&](int r) { throw std::runtime_error(r == 0 ? "r0" : "r1"); });
    } catch (const std::runtime_error & e) {
        which = e.what();
    }
    CHECK(which == "r0");

    // Pool is still healthy after failures; errors don't leak into the next run.
    int ok = 0;
    bool threw = false;
    try {
        pool.run([&](int r) { if (r == 0) ok = 1; });
    } catch (...) {
        threw = true;
    }
    CHECK(!threw && ok == 1);

    // Reentrant run() from inside a rank callback is rejected with logic_error.
    bool reentrant_rejected = false;
    try {
        pool.run([&](int r) {
            if (r == 0) pool.run([](int) {});
        });
    } catch (const std::logic_error &) {
        reentrant_rejected = true;
    }
    CHECK(reentrant_rejected);

    // on_start failure surfaces on every run for that rank.
    rdna4::runtime::PersistentRankPool::Options o;
    o.ranks = 2;
    o.on_start = [](int r) { if (r == 1) throw std::runtime_error("bind failed"); };
    rdna4::runtime::PersistentRankPool bad(std::move(o));
    bool bind_err = false;
    try {
        bad.run([](int) {});
    } catch (const std::runtime_error & e) {
        bind_err = std::string(e.what()) == "bind failed";
    }
    CHECK(bind_err);

    bool invalid = false;
    try {
        rdna4::runtime::PersistentRankPool none(0);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    CHECK(invalid);
}

struct CountingDestroy {
    std::vector<int> * log = nullptr;
    void operator()(int h) const { if (log) log->push_back(h); }
};

rdna4::runtime::GraphKey split_key(std::uint16_t splits, std::uint8_t rank = 0) {
    rdna4::runtime::GraphKey k{};
    k.swa_splits = splits;
    k.global_splits = splits;
    k.rank = rank;
    return k;
}

void test_graph_bucket_cache() {
    std::vector<int> destroyed;
    {
        rdna4::runtime::GraphBucketCache<rdna4::runtime::GraphKey, int, CountingDestroy, 3> cache(
            CountingDestroy{&destroyed});
        CHECK(cache.capacity() == 3);
        CHECK(cache.size() == 0);
        CHECK(cache.find(split_key(1)) == 0);

        CHECK(!cache.insert(split_key(1), 101));
        CHECK(!cache.insert(split_key(4), 104));
        CHECK(!cache.insert(split_key(8), 108));
        CHECK(cache.size() == 3);
        CHECK(destroyed.empty());

        // Same splits on a different rank is a different bucket.
        CHECK(!cache.contains(split_key(1, 1)));

        // Touch 1 so 4 becomes least recently used, then insert 16 -> evicts (and destroys) 4.
        CHECK(cache.find(split_key(1)) == 101);
        CHECK(cache.insert(split_key(16), 116));
        CHECK(destroyed.size() == 1 && destroyed[0] == 104);
        CHECK(!cache.contains(split_key(4)));
        CHECK(cache.find(split_key(16)) == 116);
        CHECK(cache.find(split_key(8)) == 108);

        // Replacing an existing key destroys the old handle.
        CHECK(cache.insert(split_key(8), 208));
        CHECK(destroyed.size() == 2 && destroyed[1] == 108);
        CHECK(cache.find(split_key(8)) == 208);
        CHECK(cache.size() == 3);

        CHECK(cache.erase(split_key(1)));
        CHECK(!cache.erase(split_key(1)));
        CHECK(destroyed.size() == 3 && destroyed[2] == 101);
        CHECK(cache.size() == 2);

        cache.reset();
        CHECK(cache.size() == 0);
        CHECK(destroyed.size() == 5);

        CHECK(!cache.insert(split_key(2), 302));
    }
    // Destructor releases remaining handles (RAII teardown).
    CHECK(destroyed.size() == 6 && destroyed.back() == 302);
}

void test_single_transfer_decode_out() {
    using rdna4::runtime::SingleTransferDecodeOut;
    static_assert(sizeof(SingleTransferDecodeOut) == 12);
    CHECK(offsetof(SingleTransferDecodeOut, argmax_id) == 0);
    CHECK(offsetof(SingleTransferDecodeOut, argmax_val) == 4);
    CHECK(offsetof(SingleTransferDecodeOut, nonfinite) == 8);

    // One 12-byte copy carries all three fields.
    SingleTransferDecodeOut src{4242, 17.5f, 1};
    unsigned char wire[12];
    std::memcpy(wire, &src, sizeof(wire));
    SingleTransferDecodeOut dst{};
    std::memcpy(&dst, wire, sizeof(wire));
    CHECK(dst.argmax_id == 4242 && dst.argmax_val == 17.5f && dst.nonfinite == 1);

    using rdna4::runtime::merge_argmax;
    const SingleTransferDecodeOut a{10, 3.0f, 0}, b{70000, 4.0f, 0};
    CHECK(merge_argmax(a, b).argmax_id == 70000);
    CHECK(merge_argmax(b, a).argmax_id == 70000);
    const SingleTransferDecodeOut tie_hi{90000, 3.0f, 0};
    CHECK(merge_argmax(a, tie_hi).argmax_id == 10);   // tie -> lower id
    CHECK(merge_argmax(tie_hi, a).argmax_id == 10);
    CHECK(merge_argmax(a, SingleTransferDecodeOut{5, 1.0f, 1}).nonfinite == 1);
    CHECK(merge_argmax(a, b).nonfinite == 0);
}

void test_signal_token_reservation() {
    using rdna4::runtime::reserve_signal_tokens;
    constexpr int kSlots = 8;    // g4::TP2AllReduceRing::kSlots
    constexpr int kCalls = 104;  // 52 layers x 2 AllReduces per decode step
    std::int32_t seq = 1;
    std::int32_t prev_last = 0;
    bool monotonic = true;
    for (int step = 0; step < 1000; ++step) {
        const std::int32_t base = reserve_signal_tokens(seq, kCalls);
        if (base <= prev_last) monotonic = false;
        prev_last = base + kCalls - 1;
        // The device derives slot = token % kSlots; the step's first slot must match host StepArgs.ring_slot.
        if (base % kSlots < 0 || base % kSlots >= kSlots) monotonic = false;
    }
    CHECK(monotonic);
    CHECK(seq == 1 + 1000 * kCalls);

    // Interleaving with host-side next_token_and_slot style increments stays strictly increasing.
    seq = 500;
    const std::int32_t b0 = reserve_signal_tokens(seq, kCalls);
    const std::int32_t host_tok = seq++;
    const std::int32_t b1 = reserve_signal_tokens(seq, kCalls);
    CHECK(b0 == 500 && host_tok == 500 + kCalls && b1 == host_tok + 1);

    // Wrap: a block never straddles the wrap limit and restarts at 1.
    seq = 1000 - 10;
    const std::int32_t w = reserve_signal_tokens(seq, kCalls, 1000);
    CHECK(w == 1 && seq == 1 + kCalls);
    seq = 1000 - kCalls + 1;
    CHECK(reserve_signal_tokens(seq, kCalls, 1000) == 1000 - kCalls + 1);
    seq = 0;
    CHECK(reserve_signal_tokens(seq, kCalls) == 1);
    seq = -7;
    CHECK(reserve_signal_tokens(seq, kCalls) == 1);
}

void test_planner_prefill_batch() {
    const auto w = fake_muse_index();
    // Fused FFN prefill: single headless 16GB runs 512-token prefill chunks within the same budget.
    {
        const auto h = make_single_9070_headless();
        rdna4::UserRequest u;
        u.context = 4096;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.runnable);
        const auto & mp = std::get<rdna4::MusePlan>(p.backend);
        CHECK(mp.max_batch == 512);
    }
    {
        const auto h = make_dual_9070_9060();
        rdna4::UserRequest u;
        u.context = 8192;
        const auto p = rdna4::make_plan(h, nullptr, w, u);
        CHECK(p.runnable);
        const auto & mp = std::get<rdna4::MusePlan>(p.backend);
        CHECK(mp.max_batch == 1024);
    }
}

// ---------------------------------------------------------------------------------------------
// DFlash-2 drafter (backends/muse_glimmer/dflash.hpp): config, math, context ring, rounds
// ---------------------------------------------------------------------------------------------

struct FakeMeta {
    std::map<std::string, std::int64_t> i;
    std::map<std::string, double> f;
    std::map<std::string, bool> b;
    std::map<std::string, std::vector<std::int64_t>> a;
    std::map<std::string, std::string> s;
    mg::dfl::MetaSource source() const {
        mg::dfl::MetaSource m;
        m.i64 = [this](const std::string & k) -> std::optional<std::int64_t> {
            const auto it = i.find(k);
            return it == i.end() ? std::nullopt : std::optional<std::int64_t>(it->second);
        };
        m.f64 = [this](const std::string & k) -> std::optional<double> {
            const auto it = f.find(k);
            return it == f.end() ? std::nullopt : std::optional<double>(it->second);
        };
        m.boolean = [this](const std::string & k) -> std::optional<bool> {
            const auto it = b.find(k);
            return it == b.end() ? std::nullopt : std::optional<bool>(it->second);
        };
        m.i64_arr = [this](const std::string & k) {
            const auto it = a.find(k);
            return it == a.end() ? std::vector<std::int64_t>{} : it->second;
        };
        m.str = [this](const std::string & k) {
            const auto it = s.find(k);
            return it == s.end() ? std::string{} : it->second;
        };
        return m;
    }
};

// The metadata of dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf.
FakeMeta muse_dflash_meta() {
    FakeMeta m;
    m.s["general.architecture"] = "dflash";
    m.i["dflash.block_count"] = 5;
    m.i["dflash.embedding_length"] = 6656;
    m.i["dflash.feed_forward_length"] = 19968;
    m.i["dflash.attention.head_count"] = 32;
    m.i["dflash.attention.head_count_kv"] = 8;
    m.i["dflash.attention.key_length"] = 128;
    m.i["dflash.attention.value_length"] = 128;
    m.b["dflash.attention.causal"] = false;
    m.i["dflash.attention.sliding_window"] = 2048;
    m.a["dflash.attention.sliding_window_pattern"] = {1, 1, 1, 1, 1};
    m.f["dflash.rope.freq_base"] = 500000.0;
    m.f["dflash.attention.layer_norm_rms_epsilon"] = 9.999999747378752e-06;
    m.i["dflash.block_size"] = 16;
    m.i["dflash.conv_kernel_size"] = 2;
    m.i["dflash.conv_group_size"] = 16;
    m.i["dflash.selector_rank"] = 256;
    m.i["dflash.selector_top_k"] = 16;
    m.a["dflash.target_layers"] = {2, 14, 26, 38, 50};
    m.i["tokenizer.ggml.mask_token_id"] = 201818;
    return m;
}

template <class F>
bool throws_invalid(F && f) {
    try { f(); } catch (const std::invalid_argument &) { return true; }
    return false;
}

template <class F>
bool throws_logic(F && f) {
    try { f(); } catch (const std::logic_error &) { return true; }
    return false;
}

void test_dflash_config() {
    using mg::dfl::DflashConfig;
    const mg::dfl::TargetShape muse{52, 6656, 202048};
    const DflashConfig c = DflashConfig::parse(muse_dflash_meta().source());
    CHECK(c.n_layers == 5 && c.n_embd == 6656 && c.n_ff == 19968);
    CHECK(c.n_head == 32 && c.n_head_kv == 8 && c.head_dim == 128 && c.value_dim == 128);
    CHECK(!c.causal && c.window == 2048);
    CHECK(c.rope_base == 500000.0f && std::fabs(c.eps - 1e-5f) < 1e-9f);
    CHECK(c.block_size == 16 && c.conv_kernel == 2 && c.conv_group == 16);
    CHECK(c.selector_rank == 256 && c.selector_top_k == 16 && c.mask_token == 201818);
    CHECK(c.groups() == 416 && c.conv_proj_rows() == 1664);          // 6656 / 16 groups, [2 sides][2 taps][416]
    CHECK(c.q_dim() == 4096 && c.kv_dim() == 1024 && c.n_taps() == 5 && c.fc_in() == 33280);
    bool valid = true;
    try { c.validate(muse); } catch (const std::exception &) { valid = false; }
    CHECK(valid);

    // GGUF target_layers name a layer INPUT: tap k = output of 0-based layer target_layers[k] - 1.
    const int expect_after[5] = {1, 13, 25, 37, 49};
    for (int k = 0; k < 5; ++k) CHECK(c.tap_after_layer(k) == expect_after[k]);
    const auto slots = c.tap_slots(52);
    CHECK(slots.size() == 52);
    int tapped = 0;
    for (int il = 0; il < 52; ++il) {
        if (slots[static_cast<size_t>(il)] >= 0) {
            ++tapped;
            CHECK(c.tap_after_layer(slots[static_cast<size_t>(il)]) == il);
        }
    }
    CHECK(tapped == 5 && slots[1] == 0 && slots[13] == 1 && slots[49] == 4 && slots[2] == -1 && slots[50] == -1 && slots[51] == -1);

    // Rejections with a clear message.
    auto bad = [&](auto mutate) {
        FakeMeta m = muse_dflash_meta();
        mutate(m);
        return throws_invalid([&] { DflashConfig::parse(m.source()).validate(muse); });
    };
    CHECK(bad([](FakeMeta & m) { m.s["general.architecture"] = "muse-glimmer"; }));
    CHECK(bad([](FakeMeta & m) { m.i.erase("dflash.block_size"); }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.embedding_length"] = 5120; }));
    CHECK(bad([](FakeMeta & m) { m.b["dflash.attention.causal"] = true; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.conv_kernel_size"] = 3; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.conv_group_size"] = 15; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.selector_top_k"] = 8; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.selector_rank"] = 128; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.attention.sliding_window"] = 4096; }));
    CHECK(bad([](FakeMeta & m) { m.a["dflash.target_layers"] = {2, 14, 26, 38, 52}; }));   // 52 is no layer input of 52 layers
    CHECK(bad([](FakeMeta & m) { m.a["dflash.target_layers"] = {0, 14}; }));               // the embedding is no tap
    CHECK(bad([](FakeMeta & m) { m.a["dflash.target_layers"] = {14, 2}; }));
    CHECK(bad([](FakeMeta & m) { m.a["dflash.target_layers"] = {}; }));
    CHECK(bad([](FakeMeta & m) { m.i.erase("tokenizer.ggml.mask_token_id"); }));
    CHECK(bad([](FakeMeta & m) { m.i["tokenizer.ggml.mask_token_id"] = 202048; }));
    CHECK(bad([](FakeMeta & m) { m.a["dflash.attention.sliding_window_pattern"] = {1, 0, 1, 1, 1}; }));
    CHECK(bad([](FakeMeta & m) { m.i["dflash.attention.key_length"] = 64; }));
}

void set_env(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

void test_dflash_options() {
    const auto c = mg::dfl::DflashConfig::parse(muse_dflash_meta().source());
    set_env("MOFU_MUSE_DFLASH_BLOCK", nullptr);
    set_env("MOFU_MUSE_DFLASH_CONF", nullptr);
    set_env("MOFU_MUSE_DFLASH_SELECTOR", nullptr);
    auto o = mg::dfl::DflashOptions::from_env(c);
    CHECK(o.block == 8 && o.max_drafts() == 7 && std::fabs(o.conf - 0.5) < 1e-12 && o.selector);
    set_env("MOFU_MUSE_DFLASH_BLOCK", "6");
    set_env("MOFU_MUSE_DFLASH_CONF", "0");
    set_env("MOFU_MUSE_DFLASH_SELECTOR", "0");
    o = mg::dfl::DflashOptions::from_env(c);
    CHECK(o.block == 6 && o.max_drafts() == 5 && o.conf == 0.0 && !o.selector);
    set_env("MOFU_MUSE_DFLASH_BLOCK", "16");
    o = mg::dfl::DflashOptions::from_env(c);
    CHECK(o.block == 16 && o.max_drafts() == mg::dfl::kVerifyRowsMax - 1);   // verify windows stay <= 8 rows
    for (const char * badv : {"1", "17", "x", "8x"}) {
        set_env("MOFU_MUSE_DFLASH_BLOCK", badv);
        CHECK(throws_invalid([&] { (void)mg::dfl::DflashOptions::from_env(c); }));
    }
    set_env("MOFU_MUSE_DFLASH_BLOCK", nullptr);
    set_env("MOFU_MUSE_DFLASH_CONF", "1.5");
    CHECK(throws_invalid([&] { (void)mg::dfl::DflashOptions::from_env(c); }));
    set_env("MOFU_MUSE_DFLASH_CONF", nullptr);
    set_env("MOFU_MUSE_DFLASH_SELECTOR", nullptr);
    // Graph (default on) / GPU head hand-off (default off) switches: strict 0 / 1.
    set_env("MOFU_MUSE_DFLASH_GRAPH", nullptr);
    set_env("MOFU_MUSE_DFLASH_HEAD_SPIN", nullptr);
    o = mg::dfl::DflashOptions::from_env(c);
    CHECK(o.graph && !o.head_spin);
    set_env("MOFU_MUSE_DFLASH_GRAPH", "0");
    set_env("MOFU_MUSE_DFLASH_HEAD_SPIN", "1");
    o = mg::dfl::DflashOptions::from_env(c);
    CHECK(!o.graph && o.head_spin);
    set_env("MOFU_MUSE_DFLASH_GRAPH", "1");
    set_env("MOFU_MUSE_DFLASH_HEAD_SPIN", "0");
    o = mg::dfl::DflashOptions::from_env(c);
    CHECK(o.graph && !o.head_spin);
    for (const char * badv : {"2", "on", "01", "-1"}) {
        set_env("MOFU_MUSE_DFLASH_GRAPH", badv);
        CHECK(throws_invalid([&] { (void)mg::dfl::DflashOptions::from_env(c); }));
        set_env("MOFU_MUSE_DFLASH_GRAPH", nullptr);
        set_env("MOFU_MUSE_DFLASH_HEAD_SPIN", badv);
        CHECK(throws_invalid([&] { (void)mg::dfl::DflashOptions::from_env(c); }));
        set_env("MOFU_MUSE_DFLASH_HEAD_SPIN", nullptr);
    }
    // A drafter trained with a smaller block caps the default and the override.
    auto small = c;
    small.block_size = 4;
    CHECK(mg::dfl::DflashOptions::from_env(small).block == 4);
}

// The dynamic conv against an independent llama.cpp-style formulation (build_dflash2_conv: coefficients reshaped
// [group][tap][side][token], repeated over each group's channels, added to the base, taps read the block's rows
// shifted down by `tap` with zero padding).
void test_dflash_conv() {
    constexpr int rows = 6, H = 64, group = 16, kernel = 2, groups = H / group, stride = 2 * kernel * groups;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<float> x(rows * H), dyn(rows * stride), base(2 * kernel * H), resid(rows * H);
    for (auto & v : x) v = U(rng);
    for (auto & v : dyn) v = U(rng);
    for (auto & v : base) v = U(rng);
    for (auto & v : resid) v = U(rng);
    for (int side = 0; side < 2; ++side) {
        std::vector<float> got(rows * H), want(rows * H, 0.0f);
        mg::dfl::conv_ref(x.data(), dyn.data(), stride, base.data(), side, nullptr, got.data(), rows, H, group);
        for (int tap = 0; tap < kernel; ++tap)
            for (int b = 0; b < rows; ++b)
                for (int c = 0; c < H; ++c) {
                    const float coeff = dyn[static_cast<size_t>(b) * stride + ((side * kernel + tap) * groups) + c / group];
                    const float w = coeff + base[static_cast<size_t>((side * kernel + tap) * H + c)];
                    const float val = b - tap >= 0 ? x[static_cast<size_t>((b - tap) * H + c)] : 0.0f;   // pad_ext left by tap
                    want[static_cast<size_t>(b * H + c)] += w * val;
                }
        float err = 0.0f;
        for (int i = 0; i < rows * H; ++i) err = std::max(err, std::fabs(got[static_cast<size_t>(i)] - want[static_cast<size_t>(i)]));
        CHECK(err < 1e-5f);
        // Row 0 reads only itself (causal along the block, no context rows).
        for (int c = 0; c < H; ++c) {
            const float w0 = base[static_cast<size_t>(side * kernel * H + c)] + dyn[static_cast<size_t>(side * kernel * groups + c / group)];
            CHECK(std::fabs(got[static_cast<size_t>(c)] - w0 * x[static_cast<size_t>(c)]) < 1e-5f);
        }
        // The residual form: out = resid + conv.
        std::vector<float> with_res(rows * H);
        mg::dfl::conv_ref(x.data(), dyn.data(), stride, base.data(), side, resid.data(), with_res.data(), rows, H, group);
        float rerr = 0.0f;
        for (int i = 0; i < rows * H; ++i)
            rerr = std::max(rerr, std::fabs(with_res[static_cast<size_t>(i)] - (resid[static_cast<size_t>(i)] + got[static_cast<size_t>(i)])));
        CHECK(rerr < 1e-5f);
    }
    // Each group's 16 channels share one dynamic coefficient: changing one coefficient moves only its group.
    std::vector<float> a(rows * H), b2(rows * H);
    mg::dfl::conv_ref(x.data(), dyn.data(), stride, base.data(), 0, nullptr, a.data(), rows, H, group);
    auto dyn2 = dyn;
    dyn2[static_cast<size_t>(3) * stride + 0 * groups + 2] += 1.0f;   // row 3, side 0, tap 0, group 2
    mg::dfl::conv_ref(x.data(), dyn2.data(), stride, base.data(), 0, nullptr, b2.data(), rows, H, group);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < H; ++c) {
            const bool moved = std::fabs(a[static_cast<size_t>(r * H + c)] - b2[static_cast<size_t>(r * H + c)]) > 1e-6f;
            CHECK(moved == (r == 3 && c / group == 2));
        }
}

void test_dflash_rope_norm() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::array<float, 128> q{}, k{};
    for (auto & v : q) v = U(rng);
    for (auto & v : k) v = U(rng);
    // pos 0 is the identity; rotation keeps the norm.
    auto r0 = q;
    mg::dfl::rope_neox_ref(r0.data(), 0, 500000.0f);
    float d0 = 0.0f;
    for (int i = 0; i < 128; ++i) d0 = std::max(d0, std::fabs(r0[static_cast<size_t>(i)] - q[static_cast<size_t>(i)]));
    CHECK(d0 < 1e-7f);
    auto norm = [](const std::array<float, 128> & v) { double s = 0; for (float x : v) s += double(x) * x; return s; };
    auto r9 = q;
    mg::dfl::rope_neox_ref(r9.data(), 9876, 500000.0f);
    CHECK(std::fabs(norm(r9) - norm(q)) < 1e-4);
    // NEOX pairs dimension i with i + 64 (not 2i / 2i + 1): dimension 0 at pos 1 rotates by exactly 1 rad with dim 64.
    std::array<float, 128> e{};
    e[0] = 1.0f;
    mg::dfl::rope_neox_ref(e.data(), 1, 500000.0f);
    CHECK(std::fabs(e[0] - std::cos(1.0f)) < 1e-6f && std::fabs(e[64] - std::sin(1.0f)) < 1e-6f && std::fabs(e[1]) < 1e-7f);
    // Attention scores depend only on the position difference.
    auto dot_at = [&](int pq, int pk) {
        auto a = q, b = k;
        mg::dfl::rope_neox_ref(a.data(), pq, 500000.0f);
        mg::dfl::rope_neox_ref(b.data(), pk, 500000.0f);
        double s = 0;
        for (int i = 0; i < 128; ++i) s += double(a[static_cast<size_t>(i)]) * b[static_cast<size_t>(i)];
        return s;
    };
    CHECK(std::fabs(dot_at(5007, 5000) - dot_at(2055, 2048)) < 1e-3);
    // RMSNorm with weights.
    std::array<float, 4> x{1.0f, -2.0f, 3.0f, -4.0f}, w{1.0f, 2.0f, 0.5f, 1.0f}, y{};
    mg::dfl::rms_norm_ref(x.data(), w.data(), y.data(), 4, 0.0f);
    const float inv = 1.0f / std::sqrt(7.5f);
    CHECK(std::fabs(y[1] - (-2.0f * inv * 2.0f)) < 1e-6f && std::fabs(y[3] - (-4.0f * inv)) < 1e-6f);
}

void test_dflash_context_ring() {
    using mg::dfl::ContextRing;
    ContextRing ring(2048, 2048);
    CHECK(ring.complete(0));            // an empty window at position 0
    CHECK(!ring.complete(1));
    // A 5000-token prompt taps only the rows a draft at 5000 can read: [2953, 5000).
    const int64_t from = ContextRing::needed_from(5000, 2048);
    CHECK(from == 2953);
    // Prefill chunks of 512: chunk [2560, 3072) taps from row 393 on.
    int64_t pos = 0;
    for (int64_t off = 0; off < 5000; off += 512) {
        const int64_t chunk = std::min<int64_t>(512, 5000 - off);
        const int64_t m0 = std::max<int64_t>(0, from - pos);
        if (m0 < chunk) ring.commit(pos + m0, chunk - m0);
        if (off == 2560) CHECK(m0 == 393);
        pos += chunk;
    }
    CHECK(ring.lo() == 2953 && ring.hi() == 5000 && ring.complete(5000));
    auto v = ring.view(5000);
    CHECK(v.lo == 2953 && v.hi == 5000 && v.size() == 2047);
    // A verify of 8 rows at 5000 with 3 drafts accepted commits 4 rows; the 4 rejected rows never enter the ring.
    const std::int32_t drafts[7] = {11, 12, 13, 14, 15, 16, 17};
    const std::int32_t preds[8] = {11, 12, 13, 99, 15, 16, 17, 18};
    const auto rr = mg::dfl::accept_prefix(std::span<const std::int32_t>(drafts, 7), std::span<const std::int32_t>(preds, 8));
    CHECK(rr.accepted == 3 && rr.next == 99 && rr.commit_rows() == 4);
    ring.commit(5000, rr.commit_rows());
    CHECK(ring.hi() == 5004 && ring.complete(5004) && !ring.complete(5008));
    v = ring.view(5004);
    CHECK(v.lo == 2957 && v.hi == 5004);                       // the window slid by 4; never reads past the committed end
    // Slots wrap every 2048 positions; the valid range never exceeds the ring.
    CHECK(ring.slot(5003) == ring.slot(5003 - 2048) && ring.slot(5003) != ring.slot(5002));
    CHECK(ring.hi() - ring.lo() <= 2048);
    // Rejection of every draft: only the anchor row is committed.
    ring.commit(5004, 1);
    CHECK(ring.hi() == 5005 && ring.complete(5005));
    // Next turn (multi-turn chat): the prompt continues at 5005; its rows extend the same window.
    const int64_t from2 = ContextRing::needed_from(5105, 2048);
    CHECK(std::max<int64_t>(0, from2 - 5005) == 0);
    ring.commit(5005, 100);
    CHECK(ring.complete(5105) && ring.view(5105).lo == 5105 - 2047);
    // A gap (rows never tapped) restarts the valid range: drafts are cold, never wrong.
    ring.commit(9000, 5);
    CHECK(ring.lo() == 9000 && ring.hi() == 9005 && !ring.complete(9005));
    CHECK(ring.view(9005).lo == 9000 && ring.view(9005).hi == 9005);
    // Rewinding inside the valid range overwrites from there; positions past the new end are gone.
    ring.reset();
    ring.commit(0, 100);
    ring.commit(50, 5);
    CHECK(ring.lo() == 0 && ring.hi() == 55 && ring.complete(55) && !ring.complete(100));
    // reset() is the session reset: nothing remains.
    ring.reset();
    CHECK(ring.lo() == 0 && ring.hi() == 0 && ring.complete(0) && !ring.complete(3));
    bool threw = false;
    try { ring.commit(0, 2049); } catch (const std::logic_error &) { threw = true; }
    CHECK(threw);
    // Long decode: one row at a time across several ring wraps keeps the full window.
    ring.reset();
    for (int64_t p = 0; p < 7000; ++p) ring.commit(p, 1);
    CHECK(ring.complete(7000) && ring.hi() - ring.lo() == 2048 && ring.view(7000).size() == 2047);
}

void test_dflash_window_rule() {
    using mg::dfl::choose_rows;
    const float p[7] = {0.9f, 0.8f, 0.9f, 0.5f, 0.9f, 0.9f, 0.9f};
    // running products 0.9, 0.72, 0.648, 0.324 -> conf 0.5 keeps 3 drafts (4 rows)
    CHECK(choose_rows(std::span<const float>(p, 7), 7, 0.5) == 4);
    CHECK(choose_rows(std::span<const float>(p, 7), 7, 0.0) == 8);   // conf 0: every draft
    CHECK(choose_rows(std::span<const float>(p, 7), 2, 0.5) == 3);   // the cap wins
    CHECK(choose_rows(std::span<const float>(p, 7), 7, 0.95) == 1);  // nothing confident: a plain decode step
    CHECK(choose_rows(std::span<const float>(p, 7), 0, 0.5) == 1);
    CHECK(throws_invalid([&] { (void)choose_rows(std::span<const float>(p, 2), 3, 0.5); }));
    // accept_prefix: full acceptance takes the bonus row's prediction.
    const std::int32_t d[3] = {5, 6, 7};
    const std::int32_t all[4] = {5, 6, 7, 8};
    auto r = mg::dfl::accept_prefix(std::span<const std::int32_t>(d, 3), std::span<const std::int32_t>(all, 4));
    CHECK(r.accepted == 3 && r.next == 8 && r.commit_rows() == 4);
    const std::int32_t none[4] = {9, 6, 7, 8};
    r = mg::dfl::accept_prefix(std::span<const std::int32_t>(d, 3), std::span<const std::int32_t>(none, 4));
    CHECK(r.accepted == 0 && r.next == 9 && r.commit_rows() == 1);
}

void test_dflash_selector() {
    using mg::dfl::Cand;
    // topk_merge: value desc, id asc on ties; pads (-1) and empty GPU slots are dropped; short lists padded.
    const std::vector<Cand> in = {{1.0f, 7}, {3.0f, 9}, {3.0f, 2}, {mg::dfl::kNoCand, 4}, {2.0f, -1}, {0.5f, 1}};
    std::array<Cand, 4> out{};
    CHECK(mg::dfl::topk_merge(in, 4, out.data()) == 4);
    CHECK(out[0].id == 2 && out[1].id == 9 && out[2].id == 7 && out[3].id == 1);
    std::array<Cand, 6> out6{};
    CHECK(mg::dfl::topk_merge(in, 6, out6.data()) == 4 && out6[4].id == -1 && out6[5].id == -1);

    // A 2-row walk with rank 2 and k 2: the pairwise term flips row 1's pick away from the higher logit.
    constexpr int k = 2, rank = 2;
    auto bf = [](float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return static_cast<std::uint16_t>(u >> 16); };
    std::map<std::int32_t, std::array<std::uint16_t, rank>> pred, succ;
    pred[100] = {bf(1.0f), bf(0.0f)};   // anchor
    pred[10] = {bf(0.0f), bf(1.0f)};
    pred[11] = {bf(1.0f), bf(1.0f)};
    succ[10] = {bf(0.0f), bf(0.0f)};
    succ[11] = {bf(4.0f), bf(0.0f)};    // anchor 100 x gate 1 x 4 = +4 for candidate 11
    succ[20] = {bf(0.0f), bf(0.0f)};
    succ[21] = {bf(0.0f), bf(2.0f)};
    const Cand cands[4] = {{2.0f, 10}, {1.0f, 11}, {1.0f, 20}, {0.5f, 21}};
    const float gate[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const mg::dfl::RowFn pf = [&](std::int32_t t) { return pred.at(t).data(); };
    const mg::dfl::RowFn sf = [&](std::int32_t t) { return succ.at(t).data(); };
    std::int32_t tok[2] = {};
    float prob[2] = {};
    CHECK(mg::dfl::selector_walk(100, 2, k, rank, cands, gate, pf, sf, true, tok, prob) == 2);
    // row 0: scores 2 + 0 = 2 (id 10) vs 1 + 4 = 5 (id 11) -> 11; row 1 (prev 11): 1 + 0 vs 0.5 + 2 = 2.5 -> 21
    CHECK(tok[0] == 11 && tok[1] == 21);
    CHECK(std::fabs(prob[0] - 1.0f / (1.0f + std::exp(-3.0f))) < 1e-6f);
    CHECK(std::fabs(prob[1] - 1.0f / (1.0f + std::exp(-1.5f))) < 1e-6f);
    // Selector off: plain head argmax per row.
    CHECK(mg::dfl::selector_walk(100, 2, k, rank, cands, gate, pf, sf, false, tok, prob) == 2);
    CHECK(tok[0] == 10 && tok[1] == 20);
    // A row without candidates stops the walk.
    const Cand empty[4] = {{2.0f, 10}, {1.0f, 11}, {}, {}};
    CHECK(mg::dfl::selector_walk(100, 2, k, rank, empty, gate, pf, sf, true, tok, prob) == 1);
}

// k_dfl_topk_partial's single-pass procedure (topk_chunk_ref) against the plain sorted top-k of the chunk: same
// candidates in the same (value desc, index asc) order, including ties, empty (<= -3e38) slots, chunks shorter than
// 16 and the production chunk sizes (64000 / 138048 vocabulary rows over 64 blocks), for the GPU's 8 x 32 layout and
// degenerate layouts. Then the full path: 64 per-block partials merged by topk_merge == the row's top-16.
void test_dflash_topk_partial() {
    using mg::dfl::Cand;
    std::mt19937 rng(11);
    auto reference = [](const std::vector<float> & v, int k, Cand * out) {
        std::vector<Cand> c;
        for (size_t i = 0; i < v.size(); ++i) c.push_back(Cand{v[i], static_cast<std::int32_t>(i)});
        return mg::dfl::topk_merge(c, k, out);
    };
    const int sizes[] = {0, 1, 7, 15, 16, 17, 31, 33, 255, 256, 257, 1000, 2157, 3157, 4096};
    const int layouts[][2] = {{8, 32}, {1, 32}, {8, 1}, {3, 5}};
    for (int mode = 0; mode < 4; ++mode) {   // 0 continuous, 1 heavy ties, 2 sparse valid (mostly empty), 3 all equal
        for (const int cs : sizes) {
            std::vector<float> v(static_cast<size_t>(cs));
            for (auto & x : v) {
                if (mode == 0) x = std::uniform_real_distribution<float>(-30.0f, 30.0f)(rng);
                else if (mode == 1) x = static_cast<float>(static_cast<int>(rng() % 9)) * 0.5f;
                else if (mode == 2) x = (rng() % 50) == 0 ? std::uniform_real_distribution<float>(-5.0f, 5.0f)(rng) : -3.4e38f;
                else x = 1.25f;
            }
            if (cs > 3 && mode == 0) v[static_cast<size_t>(cs / 2)] = mg::dfl::kNoCand;   // an exact sentinel is empty too
            Cand want[16], got[16];
            const int nw = reference(v, 16, want);
            for (const auto & lay : layouts) {
                const int ng = mg::dfl::topk_chunk_ref(v.data(), cs, 16, got, lay[0], lay[1]);
                CHECK(ng == nw);
                for (int i = 0; i < 16; ++i) CHECK(got[i].id == want[i].id && got[i].val == want[i].val);
            }
        }
    }
    // Full row: 64 blocks of ceil(n / 64), global ids = offset + c0 + i, host merge over the partials.
    for (const int n : {64000, 138048, 1000, 50}) {
        std::vector<float> row(static_cast<size_t>(n));
        for (auto & x : row) x = static_cast<float>(static_cast<int>(rng() % 20000)) * 0.01f;   // ties across blocks
        const std::int32_t offset = 64000;
        const int cs = (n + 63) / 64;
        std::vector<Cand> pool;
        for (int b = 0; b < mg::dfl::kTopBlocks; ++b) {
            std::vector<float> chunk(static_cast<size_t>(cs), -3.0e38f);
            for (int i = 0; i < cs && b * cs + i < n; ++i) chunk[static_cast<size_t>(i)] = row[static_cast<size_t>(b * cs + i)];
            Cand part[16];
            mg::dfl::topk_chunk_ref(chunk.data(), cs, 16, part);
            for (auto & c : part) {
                if (c.id >= 0) c.id += offset + b * cs;
                pool.push_back(c);
            }
        }
        Cand merged[16], want[16];
        CHECK(mg::dfl::topk_merge(pool, 16, merged) == std::min(16, n));
        std::vector<Cand> all;
        for (int i = 0; i < n; ++i) all.push_back(Cand{row[static_cast<size_t>(i)], offset + i});
        mg::dfl::topk_merge(all, 16, want);
        for (int i = 0; i < 16; ++i) CHECK(merged[i].id == want[i].id && merged[i].val == want[i].val);
    }
    CHECK(throws_invalid([] { Cand o[16]; float x = 0.0f; (void)mg::dfl::topk_chunk_ref(&x, 1, 17, o); }));
}

// The per-round StepArgs the graph-captured drafter body reads: the ring view at the anchor, int32, 16 bytes.
void test_dflash_step_args() {
    mg::dfl::ContextRing ring(2048, 2048);
    auto a = mg::dfl::make_step_args(ring, 0);
    CHECK(a.s == 0 && a.lo == 0 && a.hi == 0 && a.pad == 0);
    ring.commit(0, 100);
    a = mg::dfl::make_step_args(ring, 100);
    CHECK(a.s == 100 && a.lo == 0 && a.hi == 100);
    for (int p = 100; p < 3100; p += 500) ring.commit(p, 500);   // ring now holds the last 2048 rows
    a = mg::dfl::make_step_args(ring, 3100);
    CHECK(a.s == 3100 && a.lo == 3100 - 2047 && a.hi == 3100 && a.hi - a.lo <= ring.slots());
    // An anchor behind the committed rows (a rewind) reads only rows < s.
    a = mg::dfl::make_step_args(ring, 3000);
    CHECK(a.hi == 3000 && a.lo == std::max<std::int64_t>(ring.lo(), 3000 - 2047));
    // Small window: the view never exceeds window - 1 rows.
    mg::dfl::ContextRing small(2048, 16);
    small.commit(0, 40);
    a = mg::dfl::make_step_args(small, 40);
    CHECK(a.lo == 25 && a.hi == 40);
    CHECK(throws_logic([&] { (void)mg::dfl::make_step_args(ring, -1); }));
    CHECK(throws_logic([&] { (void)mg::dfl::make_step_args(ring, std::int64_t(1) << 32); }));
    static_assert(offsetof(mg::dfl::StepArgs, s) == 0 && offsetof(mg::dfl::StepArgs, lo) == 4 && offsetof(mg::dfl::StepArgs, hi) == 8);
}

// The round bookkeeping of MuseSession::decode_greedy(token, max_predictions) on a toy deterministic target:
// whatever the drafts are (perfect, random, adversarial), the emitted tokens equal plain greedy decoding, the KV
// position and the drafter ring end exactly at the committed rows, also across reset() and multi-turn prompts.
void test_dflash_greedy_parity_sim() {
    auto target_next = [](const std::vector<std::int32_t> & hist) {   // greedy pick after the full history
        std::uint64_t h = 1469598103934665603ull;
        const size_t from = hist.size() > 6 ? hist.size() - 6 : 0;
        for (size_t i = from; i < hist.size(); ++i) h = (h ^ static_cast<std::uint64_t>(hist[i])) * 1099511628211ull;
        return static_cast<std::int32_t>(h % 97);
    };
    struct Sim {
        std::vector<std::int32_t> committed;   // tokens whose KV rows exist (pos_ == size)
        mg::dfl::ContextRing ring{2048, 2048};
    };
    std::mt19937 rng(3);
    for (int mode = 0; mode < 4; ++mode) {   // 0 perfect drafts, 1 random, 2 always wrong, 3 mixed
        Sim sim;
        std::vector<std::int32_t> plain_hist, spec_out, plain_out;
        for (int turn = 0; turn < 3; ++turn) {
            if (turn == 2) {   // session reset between conversations
                sim = Sim{};
                plain_hist.clear();
            }
            std::vector<std::int32_t> prompt(static_cast<size_t>(5 + turn * 3));
            for (auto & t : prompt) t = static_cast<std::int32_t>(rng() % 97);
            // prefill: every prompt row is committed and tapped (short prompt: all rows are inside the window)
            const int64_t p0 = static_cast<int64_t>(sim.committed.size());
            sim.committed.insert(sim.committed.end(), prompt.begin(), prompt.end());
            sim.ring.commit(p0, static_cast<int64_t>(prompt.size()));
            plain_hist.insert(plain_hist.end(), prompt.begin(), prompt.end());
            std::int32_t token = target_next(sim.committed);   // the prefill's prediction (pending)
            std::int32_t ptoken = target_next(plain_hist);
            CHECK(token == ptoken);
            for (int produced = 0; produced < 60;) {
                // drafts for (token at pos)
                CHECK(sim.ring.complete(static_cast<int64_t>(sim.committed.size())));
                const int nd = 1 + static_cast<int>(rng() % 7);
                std::vector<std::int32_t> drafts(static_cast<size_t>(nd));
                {
                    auto h = sim.committed;
                    h.push_back(token);
                    for (int i = 0; i < nd; ++i) {
                        const std::int32_t truth = target_next(h);
                        std::int32_t d = truth;
                        if (mode == 1 || (mode == 3 && (rng() % 3) == 0)) d = static_cast<std::int32_t>(rng() % 97);
                        if (mode == 2) d = (truth + 1) % 97;
                        drafts[static_cast<size_t>(i)] = d;
                        h.push_back(d);
                    }
                }
                // verify rows [token, d1 .. d_nd] at pos: row m's prediction sees committed + rows 0..m
                std::vector<std::int32_t> preds(static_cast<size_t>(nd + 1));
                auto h = sim.committed;
                h.push_back(token);
                for (int m = 0; m <= nd; ++m) {
                    preds[static_cast<size_t>(m)] = target_next(h);
                    if (m < nd) h.push_back(drafts[static_cast<size_t>(m)]);
                }
                const auto rr = mg::dfl::accept_prefix(drafts, preds);
                const int64_t pos0 = static_cast<int64_t>(sim.committed.size());
                sim.committed.push_back(token);
                for (unsigned i = 0; i < rr.accepted; ++i) sim.committed.push_back(drafts[i]);
                sim.ring.commit(pos0, rr.commit_rows());
                CHECK(sim.ring.hi() == static_cast<int64_t>(sim.committed.size()));
                for (unsigned i = 0; i < rr.accepted; ++i) spec_out.push_back(drafts[i]);
                spec_out.push_back(rr.next);
                produced += static_cast<int>(rr.commit_rows());
                token = rr.next;
                if (mode == 0) CHECK(rr.accepted == static_cast<unsigned>(nd));
                if (mode == 2) CHECK(rr.accepted == 0);
            }
            // plain greedy over the same number of predictions
            const size_t want = spec_out.size() - plain_out.size();
            for (size_t i = 0; i < want; ++i) {
                plain_hist.push_back(ptoken);
                ptoken = target_next(plain_hist);
                plain_out.push_back(ptoken);
            }
            // both sessions committed the prompt + every prediction but the last, which stays pending (a new
            // prompt follows it), so the KV contents agree token for token
            CHECK(plain_hist == sim.committed);
        }
        CHECK(spec_out == plain_out);
    }
}

// MOFU_*_KV_Q8 switch for the duration of a scope (nullptr = unset).
struct ScopedEnv {
    const char * key;
    ScopedEnv(const char * k, const char * v) : key(k) { set(v); }
    ~ScopedEnv() { set(nullptr); }
    void set(const char * v) const {
#ifdef _WIN32
        _putenv_s(key, v ? v : "");
#else
        if (v) setenv(key, v, 1); else unsetenv(key);
#endif
    }
};

void test_kv_q8_format() {
    namespace kq = rdna4::kvq8;
    // FP16 conversions: every finite value survives decode -> encode; ties round to even.
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        if (((h >> 10) & 0x1F) == 31) continue;
        if (kq::fp16_encode(kq::fp16_decode(static_cast<uint16_t>(h))) != h) { CHECK(false); break; }
    }
    CHECK(kq::fp16_decode(0x3C00) == 1.0f && kq::fp16_decode(0xC000) == -2.0f);
    CHECK(kq::fp16_encode(1.0f + 0x1p-11f) == 0x3C00 && kq::fp16_encode(1.0f + 3 * 0x1p-11f) == 0x3C02);

    // 136 B per head and token instead of 256 B; the scale plane starts right behind the codes.
    CHECK(kq::cache_bytes(true, 1, 128) == 136 && kq::cache_bytes(false, 1, 128) == 256);
    CHECK(kq::scale_offset(4112, 128) == size_t(4112) * 128);

    CHECK(kq::enabled("MOFU_MUSE_KV_Q8"));
    {
        ScopedEnv off("MOFU_MUSE_KV_Q8", "0");
        CHECK(!kq::enabled("MOFU_MUSE_KV_Q8"));
    }
}

void test_kv_q8_roundtrip() {
    namespace kq = rdna4::kvq8;
    constexpr size_t kDim = 128;
    constexpr int kHeads = 2, kCap = 37; // ring-like layout: cell = head * cap + slot
    const size_t cells = size_t(kHeads) * kCap;
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal;
    std::vector<float> src(cells * kDim);
    for (size_t cell = 0; cell < cells; ++cell)
        for (size_t d = 0; d < kDim; ++d) // group magnitudes spread over 1e-2 .. 1e2
            src[cell * kDim + d] = normal(rng) * std::pow(10.0f, static_cast<float>((cell + d / 32) % 5) - 2.0f);
    for (size_t d = 0; d < kDim; ++d) src[5 * kDim + d] = 0.0f; // all-zero row

    const size_t bytes = kq::cache_bytes(true, cells, kDim);
    std::vector<unsigned char> cache(bytes + 16, 0xA5);
    for (size_t cell = cells; cell-- > 0;) kq::store_row(cache.data(), cells, kDim, cell, &src[cell * kDim]);
    for (size_t i = bytes; i < cache.size(); ++i) CHECK(cache[i] == 0xA5); // no write past the arena slice

    std::vector<float> got(kDim), q(kDim);
    double max_dot_err = 0.0;
    for (size_t cell = 0; cell < cells; ++cell) {
        const float * x = &src[cell * kDim];
        kq::load_row(cache.data(), cells, kDim, cell, got.data());
        for (size_t g = 0; g < kDim / 32; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[g * 32 + i]));
            // half a code step, plus the FP16 rounding of the scale and of the expanded value
            const float bound = amax * (0.5f / 127.0f + 0x1p-9f);
            for (int i = 0; i < 32; ++i) CHECK(std::fabs(got[g * 32 + i] - x[g * 32 + i]) <= bound);
        }
        double dot = 0, dot_q8 = 0, qn = 0, xn = 0;
        for (size_t d = 0; d < kDim; ++d) {
            q[d] = normal(rng);
            dot += double(q[d]) * x[d];
            dot_q8 += double(q[d]) * got[d];
            qn += double(q[d]) * q[d];
            xn += double(x[d]) * x[d];
        }
        if (xn > 0) max_dot_err = std::max(max_dot_err, std::fabs(dot - dot_q8) / std::sqrt(qn * xn));
        else CHECK(dot_q8 == 0.0);
    }
    CHECK(max_dot_err < 5e-3);

    // Overwriting one slot (ring wrap, prefix rewind) leaves its neighbours untouched.
    const auto before = cache;
    std::vector<float> row(kDim, 0.75f);
    kq::store_row(cache.data(), cells, kDim, kCap + 3, row.data());
    kq::load_row(cache.data(), cells, kDim, kCap + 3, got.data());
    CHECK(std::fabs(got[0] - 0.75f) < 1e-3f && got[127] == got[0]);
    kq::store_row(cache.data(), cells, kDim, kCap + 3, &src[(kCap + 3) * kDim]);
    CHECK(cache == before);
}

// One GQA head over a full history, softmax attention with Q8_0 K/V against exact K/V.
void test_kv_q8_attention() {
    namespace kq = rdna4::kvq8;
    constexpr size_t kDim = 128, kTokens = 512;
    std::mt19937 rng(99);
    std::normal_distribution<float> normal;
    std::vector<float> k(kTokens * kDim), v(kTokens * kDim), q(kDim), kr(kDim), vr(kDim);
    for (auto & x : k) x = normal(rng);
    for (auto & x : v) x = normal(rng);
    for (auto & x : q) x = 2.0f * normal(rng);
    std::vector<unsigned char> kc(kq::cache_bytes(true, kTokens, kDim)), vc(kc.size());
    for (size_t t = 0; t < kTokens; ++t) {
        kq::store_row(kc.data(), kTokens, kDim, t, &k[t * kDim]);
        kq::store_row(vc.data(), kTokens, kDim, t, &v[t * kDim]);
    }
    const auto attend = [&](bool q8) {
        std::vector<double> o(kDim, 0.0);
        double l = 0;
        for (size_t t = 0; t < kTokens; ++t) {
            const float * kp = &k[t * kDim];
            const float * vp = &v[t * kDim];
            if (q8) {
                kq::load_row(kc.data(), kTokens, kDim, t, kr.data());
                kq::load_row(vc.data(), kTokens, kDim, t, vr.data());
                kp = kr.data();
                vp = vr.data();
            }
            double s = 0;
            for (size_t d = 0; d < kDim; ++d) s += double(q[d]) * kp[d];
            const double p = std::exp(s / std::sqrt(double(kDim)));
            l += p;
            for (size_t d = 0; d < kDim; ++d) o[d] += p * vp[d];
        }
        for (auto & x : o) x /= l;
        return o;
    };
    const auto ref = attend(false), got = attend(true);
    double err = 0, norm = 0;
    for (size_t d = 0; d < kDim; ++d) {
        err += (ref[d] - got[d]) * (ref[d] - got[d]);
        norm += ref[d] * ref[d];
    }
    CHECK(std::sqrt(err / norm) < 0.02);
}

void test_kv_q8_budget() {
    namespace kq = rdna4::kvq8;
    mg::MuseConfig cfg;
    cfg.is_swa.resize(cfg.n_layers);
    for (int32_t il = 0; il < cfg.n_layers; ++il) cfg.is_swa[il] = (il + 1) % 4 != 0;
    const auto total = [&](bool q8, int32_t ctx) {
        size_t b = 0;
        for (int32_t il = 0; il < cfg.n_layers; ++il)
            b += 2 * kq::cache_bytes(q8, size_t(cfg.kv_cap(il, ctx, 512)) * cfg.n_head_kv, cfg.head_dim);
        return b;
    };
    const size_t cells = size_t(39) * 2560 + size_t(13) * 262144;
    CHECK(total(false, 262144) == cells * 1024);
    CHECK(total(true, 262144) == cells * 544);
    CHECK(total(false, 262144) - total(true, 262144) > size_t(1590) << 20); // ~1.56 GiB per GPU
    CHECK(total(true, 100000) < total(false, 55000));                       // 100K Q8 fits where 55K FP16 did

    const auto w = fake_muse_index();
    CHECK(rdna4::needs_muse(w).kv_per_token == 52u * 544u);
    ScopedEnv off("MOFU_MUSE_KV_Q8", "0");
    CHECK(rdna4::needs_muse(w).kv_per_token == 52u * 1024u);
}

} // namespace

int main() {
    test_kv_q8_format();
    test_kv_q8_roundtrip();
    test_kv_q8_attention();
    test_kv_q8_budget();
    test_config_and_sharding();
    test_independent_tp2_split();
    test_planner();
    test_math_formulas();
    test_rank_pool_multi_iteration();
    test_rank_pool_exceptions();
    test_graph_bucket_cache();
    test_single_transfer_decode_out();
    test_signal_token_reservation();
    test_planner_prefill_batch();
    test_dflash_config();
    test_dflash_options();
    test_dflash_conv();
    test_dflash_rope_norm();
    test_dflash_context_ring();
    test_dflash_window_rule();
    test_dflash_selector();
    test_dflash_topk_partial();
    test_dflash_step_args();
    test_dflash_greedy_parity_sim();
    if (g_failed) {
        std::fprintf(stderr, "muse_glimmer_cpu_test: %d checks failed\n", g_failed);
        return 1;
    }
    std::printf("muse_glimmer_cpu_test: all checks passed\n");
    return 0;
}

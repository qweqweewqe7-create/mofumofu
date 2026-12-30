// Build explicitly with cmake --build build-hip --target nemochonk_verify_gpu_test. Needs the NemoChonk-95B GGUF and a GPU.
//
// Multi-row verification gates on the real model, under Frozen placement so that every forward sees the same experts:
//   parity <model> <prompt.txt>...  every row of a verification of width M (--widths) is bit for bit the logits of the
//                                   matching sequential decode, and keeping any prefix 1..M (the rest of the rows replaced by
//                                   wrong drafts) leaves a session whose next decode matches too. Prints a digest of all
//                                   logits, which must not change with MOFU_NEMO_GRAPH=0.
//   bounds <model> <text.txt>       the same at prompt lengths --at (default 126, 510, 2046, 8190; needs --ctx 16384):
//                                   rows cross the split-K thresholds 128 and 512, the sparse top-K 2048 and the multi-block
//                                   selector at 8192.
//   bench  <model> <prompt.txt>...  milliseconds a forward of M all-accepted rows takes, greedy (argmax only) and with every
//                                   row's logits read back (sampling), against a decode step.
//   reset  <model> <prompt.txt>     a failed verification poisons the session and reset() brings back a clean one; a rewind to
//                                   an older checkpoint plus replay() continues exactly like the original decodes.
// Options: --ctx N (8192) --primary N (0) --secondary N (-1) --threads N (16) --batch N (1024) --steps N (24)
//          --widths 2,3,4,5,6,7,8 --at 126,510,2046,8190 --reps N (2)
// Set MOFU_NEMO_VERIFY_MAX=8 for widths above the default capacity.
#include "../backends/nemochonk/backend.hpp"
#include <rdna4/engine.hpp>
#include <rdna4/tokenizer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Logits = std::vector<float>;

struct Options {
    std::string mode, model;
    std::vector<std::string> inputs;
    unsigned ctx = 8192, batch = 1024, threads = 16;
    int primary = 0, secondary = -1, steps = 24, reps = 2;
    std::vector<int> widths{2, 3, 4, 5, 6, 7, 8}, at{126, 510, 2046, 8190};
};

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}

std::vector<int> parse_list(const char* text) {
    std::vector<int> out;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoi(item));
    return out;
}

Options parse(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: nemochonk_verify_gpu_test parity|bounds|bench|reset <model> <inputs...>");
    Options o;
    o.mode = argv[1];
    o.model = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&] {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        if (a == "--ctx") o.ctx = unsigned(std::stoul(value()));
        else if (a == "--batch") o.batch = unsigned(std::stoul(value()));
        else if (a == "--threads") o.threads = unsigned(std::stoul(value()));
        else if (a == "--primary") o.primary = std::stoi(value());
        else if (a == "--secondary") o.secondary = std::stoi(value());
        else if (a == "--steps") o.steps = std::stoi(value());
        else if (a == "--reps") o.reps = std::stoi(value());
        else if (a == "--widths") o.widths = parse_list(value());
        else if (a == "--at") o.at = parse_list(value());
        else o.inputs.push_back(a);
    }
    if (o.inputs.empty()) throw std::invalid_argument("no input files");
    if (o.widths.empty()) throw std::invalid_argument("--widths must not be empty");
    if (o.at.empty()) throw std::invalid_argument("--at must not be empty");
    if (o.steps < 1 || o.reps < 1) throw std::invalid_argument("--steps and --reps must be >= 1");
    if (o.mode == "reset" && o.steps < 10) throw std::invalid_argument("reset mode requires --steps >= 10");
    return o;
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

int32_t argmax(const float* v, size_t n) {
    return int32_t(std::max_element(v, v + n) - v); // first of equal maxima, as the device argmax
}

uint64_t fnv(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// First index and size of the difference, for the log.
std::string diff_text(const float* a, const float* b, size_t n) {
    size_t first = n, count = 0;
    float worst = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(float)) == 0) continue;
        if (first == n) first = i;
        ++count;
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    char text[160];
    std::snprintf(text, sizeof(text), "%zu values differ, first %zu, max |d| %.3g", count, first, double(worst));
    return text;
}

struct Model {
    std::unique_ptr<rdna4::ModelBackend> backend;
    std::unique_ptr<rdna4::Session> session;
    rdna4::NemoChonkVerify* verify = nullptr;
    rdna4::Tokenizer tokenizer;
    size_t vocab = 0;
};

Model load(const Options& o) {
    rdna4::NemoChonkOptions no;
    no.inference.context = o.ctx;
    no.inference.placement = rdna4::Placement::Frozen;
    no.inference.primary = o.primary;
    no.inference.secondary = o.secondary;
    no.gpu_primary = o.primary;
    no.gpu_secondary = o.secondary;
    no.cpu_threads = o.threads;
    no.max_batch = o.batch;
    Model m{nullptr, nullptr, nullptr, rdna4::Tokenizer::load(o.model), 0};
    m.backend = rdna4::nemochonk_backend(no);
    const auto index = rdna4::inspect(o.model);
    m.backend->load(index, rdna4::ExecutionPlan{rdna4::identify(index.model)});
    m.vocab = m.backend->vocab();
    m.session = m.backend->create_session(o.ctx);
    m.verify = dynamic_cast<rdna4::NemoChonkVerify*>(m.session.get());
    if (!m.verify) throw std::runtime_error("the session has no multi-row verification");
    std::printf("loaded vocab=%zu verify_capacity=%u batch_verify_width=%u\n", m.vocab, m.verify->verify_capacity(),
                m.session->batch_verify_width());
    return m;
}

// The prompt, its greedy continuation toks[0..steps] and the decode logits ref[i] of toks[i] at position p0 + i. A checkpoint
// at p0 lets every case start from the same state.
struct Reference {
    std::vector<int32_t> prompt, toks;
    std::vector<Logits> ref;
    size_t p0 = 0;
};

Reference reference(Model& m, std::vector<int32_t> prompt, int steps) {
    Reference r;
    r.prompt = std::move(prompt);
    r.p0 = r.prompt.size();
    m.session->reset();
    Logits last(m.vocab);
    m.session->prefill(r.prompt, last);
    m.session->save_prefix_checkpoint();
    r.toks.push_back(argmax(last.data(), m.vocab));
    for (int i = 0; i < steps; ++i) {
        Logits l(m.vocab);
        m.session->decode(r.toks.back(), l);
        r.toks.push_back(argmax(l.data(), m.vocab));
        r.ref.push_back(std::move(l));
    }
    return r;
}

void rewind(Model& m, const Reference& r) {
    const size_t kept = m.session->rewind_prefix(r.p0);
    if (kept != r.p0) throw std::runtime_error("rewind to the prompt checkpoint failed");
}

// One verification of width M keeping `keep` rows, at the reference's checkpoint. Rows past keep get wrong drafts. Returns the
// logits digest.
uint64_t verify_case(Model& m, const Reference& r, int M, int keep, uint64_t digest, const std::string& label) {
    const size_t V = m.vocab;
    rewind(m, r);
    std::vector<int32_t> rows(r.toks.begin(), r.toks.begin() + M), preds(M);
    for (int t = keep; t < M; ++t) rows[t] = (rows[t] + 1 + t) % int32_t(V);
    Logits logits(size_t(M) * V);
    m.verify->verify_rows(rows, preds, logits);
    for (int t = 0; t < keep; ++t) {
        const bool ok = same(logits.data() + size_t(t) * V, r.ref[t].data(), V);
        expect(ok, label + " M=" + std::to_string(M) + " keep=" + std::to_string(keep) + " row " + std::to_string(t) +
                       (ok ? "" : ": " + diff_text(logits.data() + size_t(t) * V, r.ref[t].data(), V)));
        expect(preds[t] == argmax(r.ref[t].data(), V), label + " argmax row " + std::to_string(t));
        digest = fnv(digest, logits.data() + size_t(t) * V, V * sizeof(float));
    }
    m.verify->commit_verified(unsigned(keep));
    expect(m.session->committed_tokens().size() == r.p0 + size_t(keep), label + " committed length");
    // The next decode continues from the kept rows.
    Logits next(V);
    m.session->decode(r.toks[keep], next);
    const bool ok = same(next.data(), r.ref[keep].data(), V);
    expect(ok, label + " M=" + std::to_string(M) + " keep=" + std::to_string(keep) + " next decode" +
                   (ok ? "" : ": " + diff_text(next.data(), r.ref[keep].data(), V)));
    return fnv(digest, next.data(), V * sizeof(float));
}

uint64_t parity_at(Model& m, const Options& o, std::vector<int32_t> prompt, const std::string& label) {
    const int widest = *std::max_element(o.widths.begin(), o.widths.end());
    const auto r = reference(m, std::move(prompt), std::max(o.steps, widest + 1));
    uint64_t digest = 1469598103934665603ull;
    for (const auto& l : r.ref) digest = fnv(digest, l.data(), l.size() * sizeof(float));
    int cases = 0;
    const int before = failures;
    for (int M : o.widths) {
        if (M < 2 || M > int(m.verify->verify_capacity())) {
            std::printf("skip M=%d (capacity %u)\n", M, m.verify->verify_capacity());
            continue;
        }
        for (int keep = 1; keep <= M; ++keep, ++cases) digest = verify_case(m, r, M, keep, digest, label);
    }
    expect(cases > 0, label + " ran at least one verification case");
    std::printf("%s p0=%zu cases=%d %s digest=%016llx\n", label.c_str(), r.p0, cases, failures == before ? "PASS" : "FAIL",
                static_cast<unsigned long long>(digest));
    std::fflush(stdout);
    return digest;
}

void parity(Model& m, const Options& o) {
    uint64_t all = 1469598103934665603ull;
    for (const auto& path : o.inputs) {
        const uint64_t d = parity_at(m, o, m.tokenizer.encode_prompt(read_text(path)), path);
        all = fnv(all, &d, sizeof(d));
    }
    std::printf("parity digest=%016llx\n", static_cast<unsigned long long>(all));
}

void bounds(Model& m, const Options& o) {
    const auto text = m.tokenizer.encode_prompt(read_text(o.inputs.front()));
    uint64_t all = 1469598103934665603ull;
    for (int p0 : o.at) {
        if (size_t(p0) + 16 > o.ctx) throw std::invalid_argument("--at beyond --ctx");
        std::vector<int32_t> prompt;
        while (prompt.size() < size_t(p0)) prompt.insert(prompt.end(), text.begin(), text.end());
        prompt.resize(size_t(p0));
        const uint64_t d = parity_at(m, o, std::move(prompt), "at" + std::to_string(p0));
        all = fnv(all, &d, sizeof(d));
    }
    std::printf("bounds digest=%016llx\n", static_cast<unsigned long long>(all));
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Forwards of M rows over the greedy continuation, all accepted. Greedy reads only the argmaxes, sampled every row's logits.
void bench(Model& m, const Options& o) {
    const size_t V = m.vocab;
    std::vector<int> widths{1};
    const int max_m = std::min(int(m.verify->verify_capacity()), o.steps);
    for (int M = 2; M <= max_m; ++M) widths.push_back(M);
    if (m.verify->verify_capacity() >= 2 && widths.size() < 2)
        throw std::invalid_argument("bench mode requires --steps >= 2");
    for (const auto& path : o.inputs) {
        const auto r = reference(m, m.tokenizer.encode_prompt(read_text(path)), o.steps);
        std::vector<std::vector<double>> greedy(widths.size()), sampled(widths.size()), commit(widths.size());
        for (int rep = 0; rep < o.reps; ++rep) {
            for (size_t wi = 0; wi < widths.size(); ++wi) {
                const size_t w = rep % 2 ? widths.size() - 1 - wi : wi; // alternate the order against drift
                const int M = widths[w];
                for (int mode = 0; mode < 2; ++mode) {
                    rewind(m, r);
                    Logits logits(size_t(M) * V);
                    std::vector<int32_t> preds(M);
                    int forwards = 0;
                    for (int i = 0; i + M <= o.steps; i += M, ++forwards) {
                        const auto t0 = Clock::now();
                        if (M == 1) {
                            if (mode) m.session->decode(r.toks[i], logits);
                            else preds[0] = m.session->decode_greedy(r.toks[i]);
                            (mode ? sampled : greedy)[w].push_back(ms_since(t0));
                            if (mode) preds[0] = argmax(logits.data(), V);
                        } else {
                            m.verify->verify_rows({r.toks.data() + i, size_t(M)}, preds,
                                                  mode ? std::span<float>(logits) : std::span<float>{});
                            (mode ? sampled : greedy)[w].push_back(ms_since(t0));
                            const auto t1 = Clock::now();
                            m.verify->commit_verified(unsigned(M));
                            commit[w].push_back(ms_since(t1));
                        }
                        for (int t = 0; t < M; ++t) expect(preds[t] == r.toks[i + t + 1], "bench greedy row matches");
                    }
                }
            }
        }
        const double t1 = median(greedy[0]), s1 = median(sampled[0]);
        for (size_t w = 0; w < widths.size(); ++w) {
            const double g = median(greedy[w]), s = median(sampled[w]);
            std::printf("bench %s M=%d T=%.3f ms T/T1=%.3f sampled=%.3f ms (+%.3f) sampled/T1=%.3f commit=%.3f ms n=%zu\n",
                        path.c_str(), widths[w], g, g / t1, s, s - g, s / s1, median(commit[w]), greedy[w].size());
        }
        std::fflush(stdout);
    }
}

void reset_gate(Model& m, const Options& o) {
    const size_t V = m.vocab;
    const auto prompt = m.tokenizer.encode_prompt(read_text(o.inputs.front()));
    const auto r = reference(m, prompt, o.steps);
    const unsigned cap = m.verify->verify_capacity();
    const int M = int(std::min<unsigned>(cap, 4));

    // A width beyond the capacity is refused before anything runs: the session stays usable.
    rewind(m, r);
    {
        std::vector<int32_t> rows(cap + 1, r.toks[0]), preds(cap + 1);
        bool threw = false;
        try { m.verify->verify_rows(rows, preds, {}); } catch (const std::exception&) { threw = true; }
        expect(threw, "over-wide verification refused");
        Logits l(V);
        m.session->decode(r.toks[0], l);
        expect(same(l.data(), r.ref[0].data(), V), "decode after a refused verification");
    }

    // A verification that fails half way leaves the session poisoned until reset().
    if (cap >= 2) {
        rewind(m, r);
        std::vector<int32_t> rows(r.toks.begin(), r.toks.begin() + M), preds(M);
        rows[M - 1] = -3;
        bool threw = false;
        try { m.verify->verify_rows(rows, preds, {}); } catch (const std::exception&) { threw = true; }
        expect(threw, "verification with a bad token throws");
        expect(m.session->committed_tokens().empty(), "failed verification poisons the session");
        Logits l(V);
        bool refused = false;
        try { m.session->decode(r.toks[0], l); } catch (const std::exception&) { refused = true; }
        expect(refused, "decode refused until reset");
        refused = false;
        try { m.verify->commit_verified(1); } catch (const std::exception&) { refused = true; }
        expect(refused || m.session->committed_tokens().empty(), "commit after failure does not revive the session");
    }

    // reset() brings back a clean session: the same prompt gives the same decodes and verifications.
    m.session->reset();
    {
        Logits last(V);
        m.session->prefill(prompt, last);
        m.session->save_prefix_checkpoint();
        expect(argmax(last.data(), V) == r.toks[0], "prefill after reset");
        for (int i = 0; i < 3; ++i) {
            Logits l(V);
            m.session->decode(r.toks[i], l);
            expect(same(l.data(), r.ref[i].data(), V), "decode " + std::to_string(i) + " after reset");
        }
        if (cap >= 2) {
            rewind(m, r);
            (void)verify_case(m, r, M, 2, 0, "after-reset");
        }
    }

    // Mid-session rewind: decode on, rewind to the prompt checkpoint, replay the first five tokens, continue.
    rewind(m, r);
    {
        for (int i = 0; i < 10; ++i) {
            Logits l(V);
            m.session->decode(r.toks[i], l);
        }
        const size_t kept = m.session->rewind_prefix(r.p0 + 5);
        expect(kept == r.p0, "rewind lands on the prompt checkpoint");
        m.verify->replay({r.toks.data(), 5});
        expect(m.session->committed_tokens().size() == r.p0 + 5, "replay commits its tokens");
        Logits l(V);
        m.session->decode(r.toks[5], l);
        expect(same(l.data(), r.ref[5].data(), V), "decode after rewind + replay" +
                                                     (same(l.data(), r.ref[5].data(), V) ? std::string() : ": " +
                                                      diff_text(l.data(), r.ref[5].data(), V)));
        if (cap >= 2) {
            const int W = int(std::min<unsigned>(cap, 3));
            std::vector<int32_t> preds(W);
            Logits rows(size_t(W) * V);
            m.verify->verify_rows({r.toks.data() + 6, size_t(W)}, preds, rows);
            for (int t = 0; t < W; ++t)
                expect(same(rows.data() + size_t(t) * V, r.ref[6 + t].data(), V), "verification row " + std::to_string(t) +
                                                                                     " after rewind + replay");
            m.verify->commit_verified(unsigned(W));
        }
    }
    std::printf("reset %s\n", failures ? "FAIL" : "PASS");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        Model m = load(o);
        if (o.mode == "parity") parity(m, o);
        else if (o.mode == "bounds") bounds(m, o);
        else if (o.mode == "bench") bench(m, o);
        else if (o.mode == "reset") reset_gate(m, o);
        else throw std::invalid_argument("unknown mode " + o.mode);
    } catch (const std::exception& e) {
        std::printf("ERROR %s\n", e.what());
        return 2;
    }
    std::printf("nemochonk_verify_gpu_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}

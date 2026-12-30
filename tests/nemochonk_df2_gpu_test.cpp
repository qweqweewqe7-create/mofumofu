// Build explicitly with cmake --build build-hip --target nemochonk_df2_gpu_test. Needs the NemoChonk-95B GGUF, its DFlash-2
// drafter folder and a GPU. Placement is Frozen, so every forward sees the same experts and greedy output is comparable bit for bit.
//
//   parity   <model> <df2_dir> <prompt.txt>...  greedy speculative rounds with the drafter give the very logits (decode_greedy)
//                                              and tokens (decode_greedy_fast) of plain decodes. Prints a digest of the plain
//                                              logits: with --no-df2 (no drafter loaded) it must be the same, which shows that
//                                              the tap copies leave the target untouched. --dump-json FILE writes the drafts and
//                                              confidences of every anchor.
//   longctx  <model> <df2_dir> <text.txt>     the same over a --long token prompt (default 6144: past the 4096-cell SWA rings;
//                                              layer 4 has no RoPE), then a rewind into the prompt with a re-prefill and a
//                                              reset with a full prefill: tokens and acceptance must repeat exactly.
//   sampling <model> <df2_dir> <prompt.txt>   temperature 1, min-p 0.005: the first token of --trials sampled speculative
//                                              rounds against the target distribution of plain decode logits (chi-square).
// Options: --ctx N (8192) --primary N (0) --threads N (16) --batch N (1024) --steps N (48) --long N (6144) --trials N (300)
//          --dump-json FILE --no-df2 (clears MOFU_NEMO_DRAFT and MOFU_NEMO_DFLASH2: no draft of either kind)
// MOFU_NEMO_DF2_PACER defaults to 0 here (every round drafts at full width); set it to 1 to test the pacer's arms.
#include "../backends/nemochonk/backend.hpp"
#include <rdna4/engine.hpp>
#include <rdna4/sampler.hpp>
#include <rdna4/speculative.hpp>
#include <rdna4/tokenizer.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Logits = std::vector<float>;

struct Options {
    std::string mode, model, df2;
    std::vector<std::string> inputs;
    unsigned ctx = 8192, batch = 1024, threads = 16;
    int primary = 0, steps = 48, long_tokens = 6144, trials = 300;
    std::string dump_json;
    bool no_df2 = false;
};

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
    std::fflush(stdout);
}

void set_env(const char* key, const std::string& value) {
#ifdef _WIN32
    if (_putenv_s(key, value.c_str()) != 0) throw std::runtime_error(std::string("cannot set ") + key);
#else
    if (setenv(key, value.c_str(), 1) != 0) throw std::runtime_error(std::string("cannot set ") + key);
#endif
}

void unset_env(const char* key) {
#ifdef _WIN32
    if (_putenv_s(key, "") != 0) throw std::runtime_error(std::string("cannot clear ") + key);
#else
    if (unsetenv(key) != 0) throw std::runtime_error(std::string("cannot clear ") + key);
#endif
}

Options parse(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("usage: nemochonk_df2_gpu_test parity|longctx|sampling <model> <df2_dir> <inputs...>");
    Options o;
    o.mode = argv[1];
    o.model = argv[2];
    o.df2 = argv[3];
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&] {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        if (a == "--ctx") o.ctx = unsigned(std::stoul(value()));
        else if (a == "--batch") o.batch = unsigned(std::stoul(value()));
        else if (a == "--threads") o.threads = unsigned(std::stoul(value()));
        else if (a == "--primary") o.primary = std::stoi(value());
        else if (a == "--steps") o.steps = std::stoi(value());
        else if (a == "--long") o.long_tokens = std::stoi(value());
        else if (a == "--trials") o.trials = std::stoi(value());
        else if (a == "--dump-json") o.dump_json = value();
        else if (a == "--no-df2") o.no_df2 = true;
        else o.inputs.push_back(a);
    }
    if (o.mode != "parity" && o.mode != "longctx" && o.mode != "sampling") throw std::invalid_argument("unknown mode " + o.mode);
    if (o.inputs.empty()) throw std::invalid_argument("no input files");
    if (o.steps < 8 || o.trials < 50 || o.long_tokens < 64) throw std::invalid_argument("--steps >= 8, --trials >= 50, --long >= 64");
    if (o.no_df2 && o.mode != "parity") throw std::invalid_argument("--no-df2 applies to parity only");
    if (o.mode == "longctx" && unsigned(o.long_tokens + o.steps + 16) > o.ctx) throw std::invalid_argument("--ctx too small for --long");
    return o;
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

int32_t argmax(const float* v, size_t n) { return int32_t(std::max_element(v, v + n) - v); }

uint64_t fnv(uint64_t h, const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

struct Model {
    std::unique_ptr<rdna4::ModelBackend> backend;
    std::unique_ptr<rdna4::Session> session;
    rdna4::NemoChonkVerify* verify = nullptr;
    rdna4::SpeculativeSession* spec = nullptr;
    rdna4::Tokenizer tokenizer;
    size_t vocab = 0;
};

Model load(const Options& o) {
    if (o.no_df2) {
        // The control loads no drafter at all: either variable may name a DFlash-2 folder (or an MTP file) from the parent.
        unset_env("MOFU_NEMO_DRAFT");
        unset_env("MOFU_NEMO_DFLASH2");
    } else {
        set_env("MOFU_NEMO_DFLASH2", o.df2);
        if (const char* pacer = std::getenv("MOFU_NEMO_DF2_PACER"); !pacer || !*pacer) set_env("MOFU_NEMO_DF2_PACER", "0");
    }
    rdna4::NemoChonkOptions no;
    no.inference.context = o.ctx;
    no.inference.placement = rdna4::Placement::Frozen;
    no.inference.primary = o.primary;
    no.inference.secondary = -1;
    no.gpu_primary = o.primary;
    no.gpu_secondary = -1;
    no.cpu_threads = o.threads;
    no.max_batch = o.batch;
    Model m{nullptr, nullptr, nullptr, nullptr, rdna4::Tokenizer::load(o.model), 0};
    m.backend = rdna4::nemochonk_backend(no);
    const auto index = rdna4::inspect(o.model);
    m.backend->load(index, rdna4::ExecutionPlan{rdna4::identify(index.model)});
    m.vocab = m.backend->vocab();
    m.session = m.backend->create_session(o.ctx);
    m.verify = dynamic_cast<rdna4::NemoChonkVerify*>(m.session.get());
    m.spec = dynamic_cast<rdna4::SpeculativeSession*>(m.session.get());
    if (!m.verify || !m.spec) throw std::runtime_error("the session has no verification interface");
    if (!o.no_df2 && !m.verify->has_dflash()) throw std::runtime_error("the DFlash-2 drafter did not load");
    if (o.no_df2 && m.verify->has_dflash()) throw std::runtime_error("--no-df2 control loaded a DFlash-2 drafter");
    std::printf("loaded vocab=%zu verify_capacity=%u dflash=%d\n", m.vocab, m.verify->verify_capacity(), int(m.verify->has_dflash()));
    return m;
}

// The prompt, its greedy continuation toks[0..steps] and the plain decode logits ref[i] of toks[i]. A checkpoint at p0.
struct Reference {
    std::vector<int32_t> prompt, toks;
    std::vector<Logits> ref;
    size_t p0 = 0;
    uint64_t digest = 1469598103934665603ull;
};

void prefill_with_checkpoints(Model& m, const std::vector<int32_t>& prompt, std::vector<float>& last, size_t split = 0) {
    if (split && split < prompt.size()) {
        Logits ignored(m.vocab);
        m.session->prefill(std::span<const int32_t>(prompt.data(), split), ignored);
        m.session->save_prefix_checkpoint();
        m.session->prefill(std::span<const int32_t>(prompt.data() + split, prompt.size() - split), last);
    } else {
        m.session->prefill(prompt, last);
    }
    m.session->save_prefix_checkpoint();
}

Reference reference(Model& m, std::vector<int32_t> prompt, int steps, size_t split = 0) {
    Reference r;
    r.prompt = std::move(prompt);
    r.p0 = r.prompt.size();
    m.session->reset();
    Logits last(m.vocab);
    prefill_with_checkpoints(m, r.prompt, last, split);
    r.toks.push_back(argmax(last.data(), m.vocab));
    for (int i = 0; i < steps; ++i) {
        Logits l(m.vocab);
        m.session->decode(r.toks.back(), l);
        r.toks.push_back(argmax(l.data(), m.vocab));
        r.digest = fnv(r.digest, l.data(), l.size() * sizeof(float));
        r.ref.push_back(std::move(l));
    }
    return r;
}

void rewind_to(Model& m, size_t pos) {
    const size_t kept = m.session->rewind_prefix(pos);
    if (kept != pos) throw std::runtime_error("rewind to checkpoint " + std::to_string(pos) + " failed (got " + std::to_string(kept) + ")");
}

struct Anchor {
    size_t pos;
    int32_t anchor;
    std::vector<int32_t> drafts;
    std::vector<float> probs;
};

struct RunStats {
    unsigned rounds = 0, drafted = 0, produced = 0;
    double ms = 0;
    std::vector<int32_t> tokens;
};

// Greedy speculative rounds from the checkpoint at r.p0 over r.ref: with logits, each produced row must equal the plain logits.
RunStats run_greedy(Model& m, const Reference& r, bool logits, const std::string& label, std::vector<Anchor>* dump = nullptr) {
    const size_t V = m.vocab;
    const int steps = int(r.ref.size());
    RunStats s;
    int32_t token = r.toks[0];
    const auto t0 = Clock::now();
    for (int i = 0; i < steps;) {
        if (dump) {
            Anchor a{r.p0 + size_t(i), token, std::vector<int32_t>(15), std::vector<float>(15)};
            m.verify->draft_block(token, a.drafts, a.probs);
            dump->push_back(std::move(a));
        }
        const unsigned room = unsigned(std::min(8, steps - i));
        const auto block = logits ? m.spec->decode_greedy(token, room) : m.spec->decode_greedy_fast(token, room);
        expect(block.produced >= 1 && block.produced <= room, label + " produced " + std::to_string(block.produced));
        if (block.produced < 1) return s;
        ++s.rounds;
        s.drafted += block.drafted;
        s.produced += block.produced;
        for (unsigned k = 0; k < block.produced; ++k) {
            const int at = i + int(k);
            int32_t next;
            if (logits) {
                expect(block.logits.size() >= size_t(block.produced) * V, label + " logits size");
                const float* row = block.logits.data() + size_t(k) * V;
                const bool ok = same(row, r.ref[size_t(at)].data(), V);
                expect(ok, label + " logits of step " + std::to_string(at) + " differ from plain decode");
                next = argmax(row, V);
            } else {
                next = block.tokens[k];
            }
            expect(next == r.toks[size_t(at) + 1], label + " token of step " + std::to_string(at) + " differs from plain decode");
            s.tokens.push_back(next);
        }
        i += int(block.produced);
        token = r.toks[size_t(i)];
    }
    s.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    std::printf("%s: rounds=%u drafted=%u produced=%u tok/round=%.3f accept=%.1f%% %.2f ms/tok\n", label.c_str(), s.rounds,
                s.drafted, s.produced, double(s.produced) / std::max(1u, s.rounds),
                100.0 * double(s.produced - s.rounds) / std::max(1u, s.drafted), s.ms / std::max(1u, s.produced));
    std::fflush(stdout);
    return s;
}

void write_dump(const std::string& path, const std::string& label, const std::vector<Anchor>& anchors, bool first) {
    std::ofstream out(path, first ? std::ios::trunc : std::ios::app);
    if (!out) throw std::runtime_error("cannot write " + path);
    out << "{\"prompt\":\"";
    for (const char c : label) out << (c == '\\' || c == '"' ? std::string("\\") + c : std::string(1, c));
    out << "\",\"anchors\":[";
    for (size_t i = 0; i < anchors.size(); ++i) {
        const auto& a = anchors[i];
        out << (i ? "," : "") << "{\"pos\":" << a.pos << ",\"anchor\":" << a.anchor << ",\"drafts\":[";
        for (size_t k = 0; k < a.drafts.size(); ++k) out << (k ? "," : "") << a.drafts[k];
        out << "],\"probs\":[";
        for (size_t k = 0; k < a.probs.size(); ++k) out << (k ? "," : "") << a.probs[k];
        out << "]}";
    }
    out << "]}\n";
}

int parity(const Options& o) {
    auto m = load(o);
    bool first = true;
    for (const auto& path : o.inputs) {
        const auto r = reference(m, m.tokenizer.encode_prompt(read_text(path)), o.steps);
        std::printf("%s: prompt=%zu plain digest=%016llx\n", path.c_str(), r.p0, static_cast<unsigned long long>(r.digest));
        if (o.no_df2) continue;
        rewind_to(m, r.p0);
        (void)run_greedy(m, r, true, path + " greedy+logits");
        rewind_to(m, r.p0);
        std::vector<Anchor> anchors;
        (void)run_greedy(m, r, false, path + " greedy fast", o.dump_json.empty() ? nullptr : &anchors);
        if (!o.dump_json.empty()) {
            write_dump(o.dump_json, path, anchors, first);
            first = false;
        }
    }
    return failures ? 1 : 0;
}

int longctx(const Options& o) {
    auto m = load(o);
    const auto text = m.tokenizer.encode_prompt(read_text(o.inputs.front()));
    if (text.empty()) throw std::runtime_error("empty text");
    std::vector<int32_t> prompt;
    prompt.reserve(size_t(o.long_tokens));
    while (prompt.size() < size_t(o.long_tokens)) prompt.push_back(text[prompt.size() % text.size()]);
    // A checkpoint in the middle too: the rewind below goes there.
    const size_t half = prompt.size() / 2;
    const auto r = reference(m, prompt, o.steps, half);
    std::printf("long prompt=%zu (checkpoints at %zu and %zu) plain digest=%016llx\n", r.p0, half, r.p0,
                static_cast<unsigned long long>(r.digest));
    rewind_to(m, r.p0);
    const auto a = run_greedy(m, r, true, "long greedy+logits");
    rewind_to(m, r.p0);
    const auto b = run_greedy(m, r, false, "long greedy fast");
    expect(a.produced == b.produced && a.rounds == b.rounds, "the same drafts after a rewind to the prompt end");

    // Into the prompt: the rings lose what later positions overwrote; the re-prefilled rows refill them.
    rewind_to(m, half);
    {
        Logits last(m.vocab);
        m.session->prefill(std::span<const int32_t>(prompt.data() + half, prompt.size() - half), last);
        expect(argmax(last.data(), m.vocab) == r.toks[0], "re-prefill after a rewind into the prompt");
        m.session->save_prefix_checkpoint();
    }
    const auto c = run_greedy(m, r, false, "long after rewind into the prompt");
    expect(c.rounds == b.rounds && c.produced == b.produced, "the same acceptance after a rewind into the prompt");

    m.session->reset();
    {
        Logits last(m.vocab);
        m.session->prefill(prompt, last);
        m.session->save_prefix_checkpoint();
        expect(argmax(last.data(), m.vocab) == r.toks[0], "prefill after reset");
    }
    const auto d = run_greedy(m, r, false, "long after reset");
    expect(d.rounds == b.rounds && d.produced == b.produced, "the same acceptance after a reset");
    return failures ? 1 : 0;
}

int sampling(const Options& o) {
    auto m = load(o);
    const auto prompt = m.tokenizer.encode_prompt(read_text(o.inputs.front()));
    const auto r = reference(m, prompt, 8);
    rdna4::SamplerConfig config;
    config.temperature = 1.0f;
    config.top_k = 0;
    config.top_p = 1.0f;
    config.min_p = 0.005f;
    // The target law of the first token: row 0 of the round is the decode of toks[0].
    std::vector<int32_t> history = r.prompt;
    history.push_back(r.toks[0]);
    rdna4::Sampler law(config);
    const auto target = law.distribution(r.ref[0], law.recent(history));
    std::map<int32_t, unsigned> counts;
    unsigned drafted = 0, produced = 0, multi = 0;
    for (int t = 0; t < o.trials; ++t) {
        rewind_to(m, r.p0);
        auto c = config;
        c.seed = 1000u + unsigned(t);
        rdna4::Sampler sampler(c);
        const auto block = m.spec->decode_sampled(r.toks[0], 8, sampler, history);
        expect(block.produced >= 1 && block.produced <= 8, "sampled round produced " + std::to_string(block.produced));
        expect(m.session->committed_tokens().size() == r.p0 + block.produced, "sampled round committed length");
        ++counts[block.tokens[0]];
        drafted += block.drafted;
        produced += block.produced;
        multi += block.produced > 1;
    }
    // Chi-square over the tokens with an expected count of at least 5; the rest in one bin.
    double chi = 0, rest_expected = 0;
    unsigned rest_seen = 0, seen_total = 0;
    int bins = 0;
    for (const auto& c : target.items) {
        const double expected = target.prob(c.id) * o.trials;
        const auto it = counts.find(c.id);
        const unsigned seen = it == counts.end() ? 0 : it->second;
        seen_total += seen;
        if (expected >= 5) {
            chi += (seen - expected) * (seen - expected) / expected;
            ++bins;
        } else {
            rest_expected += expected;
            rest_seen += seen;
        }
    }
    const unsigned outside = unsigned(o.trials) - seen_total; // tokens the target law cannot produce
    expect(outside == 0, std::to_string(outside) + " first tokens outside the target support");
    if (rest_expected > 0) {
        chi += (rest_seen - rest_expected) * (rest_seen - rest_expected) / rest_expected;
        ++bins;
    }
    const int dof = std::max(1, bins - 1);
    const double z = (chi - dof) / std::sqrt(2.0 * dof);
    std::printf("sampling: trials=%d drafted=%u produced=%u multi-token rounds=%u support=%zu bins=%d chi2=%.2f dof=%d z=%.2f\n",
                o.trials, drafted, produced, multi, target.items.size(), bins, chi, dof, z);
    expect(z < 4.0, "first-token law differs from the target (z >= 4)");
    expect(drafted > 0, "no round drafted (MOFU_NEMO_DF2_PACER=0 forces drafting)");
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto o = parse(argc, argv);
        int rc = 0;
        if (o.mode == "parity") rc = parity(o);
        else if (o.mode == "longctx") rc = longctx(o);
        else rc = sampling(o);
        std::printf("%s: %d failure(s)\n", o.mode.c_str(), failures);
        return rc;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}

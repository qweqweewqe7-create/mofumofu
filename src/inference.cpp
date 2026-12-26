// Generic session and backend factory. Family-specific loading and forward passes live in
// backend_gemma.cpp and backend_deepseek.cpp behind backend::Context.
#include "backend_common.hpp"
#include "backend.hpp"
#include <rdna4/prefix_cache.hpp>
#include "../backends/qwen4exp/backend.hpp"
#include "../backends/muse_glimmer/backend.hpp"
#include "../backends/nemochonk/backend.hpp"
#include "../backends/generic/backend.hpp"
#include "../backends/inkling2/backend.hpp"
#include <cstdlib>
#include <stdexcept>

namespace rdna4 {
// backend_gemma_moe.cpp
std::unique_ptr<ModelBackend> gemma_moe_backend(const InferenceOptions&, const GemmaMoePlan*);
#ifdef MOFU_QWEN35_HIP
// backends/qwen35
std::unique_ptr<ModelBackend> qwen35_backend(const InferenceOptions&, const Qwen35Plan&);
#endif

namespace {
using backend::Context;
using backend::Id;

// DFlash-2 drafter of the qwen4exp engine, set by --draft.
std::filesystem::path qwen4exp_drafter() {
#ifdef _WIN32
    const auto* value=_wgetenv(L"MOFU_QFN_DFLASH2");
    return value && std::wstring_view(value)!=L"0"?value:std::filesystem::path{};
#else
    const auto* value=std::getenv("MOFU_QFN_DFLASH2");
    return value && std::string_view(value)!="0"?value:std::filesystem::path{};
#endif
}

class Sequence final : public Session {
    std::shared_ptr<Context> state;
    PrefixLedger ledger;
    unsigned pos=0;
public:
    explicit Sequence(std::shared_ptr<Context> s) : state(std::move(s)) { reset(); }
    void reset() override {
        ledger.begin_reset();
        state->clear(state->reset_mode);
        pos=0;
        ledger.finish_reset();
    }
    std::span<const Id> committed_tokens() const override { return ledger.committed(); }
    std::size_t rewind_prefix(std::size_t max_keep) override {
        if (ledger.poisoned() || !max_keep || max_keep > ledger.size() || max_keep > pos) return 0;
        const auto kept = state->rewind_prefix(max_keep, ledger.max_written());
        if (!kept || kept > max_keep) return 0;
        pos = unsigned(kept);
        ledger.truncate(kept);
        return kept;
    }
    bool needs_prefix_checkpoints() const override { return state->needs_checkpoints(); }
    void save_prefix_checkpoint() override {
        if (!ledger.poisoned() && pos) state->save_checkpoint();
    }
    void prefill(std::span<const Id> ids,std::span<float> logits) override {
        if(ledger.poisoned()) throw std::runtime_error("reset required after failed step");
        if(ids.empty() || ids.size()>state->limit-pos || logits.size()!=state->vocab)
            throw std::invalid_argument("bad token count, context or logits size");
        for(Id id:ids) if(id<0 || unsigned(id)>=state->vocab) throw std::invalid_argument("token out of range");
        ledger.begin_write(ids.size());
        state->forward(ids,pos,logits);
        pos+=unsigned(ids.size());
        ledger.commit(ids);
    }
    void decode(Id token,std::span<float> logits) override { prefill({&token,1},logits); }
    unsigned batch_verify_width() const override { return state->batch_verify_width(); }
    unsigned verify_greedy(Id token, std::span<const Id> draft, Id& next) override {
        if (ledger.poisoned() || token < 0 || unsigned(token) >= state->vocab ||
            draft.size() >= batch_verify_width() || draft.size() >= state->limit - pos)
            throw std::invalid_argument("invalid verify state or width");
        for (const auto id : draft)
            if (id < 0 || unsigned(id) >= state->vocab) throw std::invalid_argument("verify token out of range");
        ledger.begin_write(1 + draft.size());
        const auto accepted = state->verify_greedy(token, draft, next);
        if (accepted > draft.size()) throw std::runtime_error("invalid accepted draft count");
        pos += 1 + accepted;
        ledger.commit_one(token);
        if (accepted) ledger.commit(draft.first(accepted));
        return accepted;
    }
};

class Native final : public ModelBackend {
    InferenceOptions opt;
    std::optional<PlacementPlan> placement;
    std::shared_ptr<Context> state;
    std::unique_ptr<ModelBackend> delegated;
    PlacementPlan resolved;
public:
    explicit Native(InferenceOptions o):opt(o){}
    Native(InferenceOptions o, const PlacementPlan& p):opt(o),placement(p){}
    void load(const WeightIndex& w,const ExecutionPlan& p) override {
        if(state || delegated) throw std::logic_error("backend already loaded");
        auto family=identify(w.model);
        if(placement && (!placement->runnable || placement->family!=family))
            throw std::invalid_argument("placement plan does not match the model");
        if(opt.context>max_context(w)) throw std::invalid_argument(context_too_long(w,opt.context));
        if(w.files.empty() || family!=p.family || !opt.context ||
           !opt.batch || opt.batch>4096 || !opt.threads || opt.threads>128 ||
           opt.primary<0 || opt.secondary< -1 || opt.primary==opt.secondary)
            throw std::invalid_argument("invalid model or backend options");
        std::shared_ptr<Context> s;
        if(family=="gemma4-31b") s=backend::load_gemma(opt,w);
        else if(family=="deepseek-v4.1-flash") {
            const auto* plan=placement?&std::get<DeepSeekPlan>(placement->backend):nullptr;
            s=backend::load_deepseek(opt,w,plan,placement?&placement->cpu:nullptr);
        }
        else if(family=="gemma4-26b-a4b") {
            const auto* plan=placement?std::get_if<GemmaMoePlan>(&placement->backend):nullptr;
            auto moe=gemma_moe_backend(opt,plan);
            moe->load(w,p);
            delegated=std::move(moe);
            return;
        }
        else if(qwen4exp_family(family)) {
            Qwen4ExpPlan manual;
            if(!placement) {
                UserRequest request;
                request.primary=opt.primary;
                request.secondary=opt.secondary;
                request.context=opt.context;
                request.max_batch=opt.batch;
                request.threads=opt.threads;
                request.draft_path=qwen4exp_drafter();
                if(!request.draft_path.empty()) request.draft_bytes=std::filesystem::file_size(request.draft_path);
                auto planned=make_plan(hardware(),nullptr,w,request);
                if(!planned.runnable) throw std::runtime_error(planned.rationale.empty()?"the model does not fit":planned.rationale.back());
                manual=std::get<Qwen4ExpPlan>(std::move(planned.backend));
            }
            const auto& plan=placement?std::get<Qwen4ExpPlan>(placement->backend):manual;
            qx::BackendOptions qo;
            qo.inference=opt;
            qo.vram_reserve=plan.vram_reserve_bytes;
            qo.kv_q8=plan.kv_q8;
            qo.inference.secondary=plan.second_gpu;
            qo.second_reserve=plan.second_reserve_bytes;
            qo.expert_ram=plan.host_pinned_bytes;
            qo.expert_loose=plan.host_arena_bytes-plan.host_pinned_bytes;
            const auto* draft=std::getenv("MOFU_QWEN4_DRAFT");
            qo.draft=!(draft && std::string_view(draft)=="0");
            qo.drafter=qwen4exp_drafter();
            delegated=qx::make_backend(std::move(qo));
            delegated->load(w,p);
            resolved.backend=plan;
            return;
        }
        else if(qwen35_family(family)) {
#ifdef MOFU_QWEN35_HIP
            Qwen35Plan plan;
            if(placement) plan=std::get<Qwen35Plan>(placement->backend);
            else {
                UserRequest request;
                request.primary=opt.primary;
                request.secondary=opt.secondary;
                request.context=opt.context;
                request.max_batch=opt.batch;
                request.threads=opt.threads;
                auto planned=make_plan(hardware(),nullptr,w,request);
                if(!planned.runnable) throw std::runtime_error(planned.rationale.empty()?"the model does not fit":planned.rationale.back());
                plan=std::get<Qwen35Plan>(std::move(planned.backend));
            }
            delegated=qwen35_backend(opt,plan);
            delegated->load(w,p);
            resolved.backend=std::move(plan);
            return;
#else
            throw std::runtime_error(qwen35_unavailable(w.model));
#endif
        }
        else if(family=="muse-glimmer-30b") {
            MuseGlimmerOptions mo;
            mo.inference=opt;
            if(placement) {
                const auto& mp=std::get<MusePlan>(placement->backend);
                mo.tp2=mp.tp2;
                mo.dev_small=mp.dev_small;
                mo.dev_large=mp.dev_large;
                mo.ratio_small=mp.ratio_small;
                mo.vram_reserve_large=mp.vram_reserve_large;
                mo.vram_reserve_small=mp.vram_reserve_small;
                mo.max_batch=mp.max_batch;
                opt.primary=mp.dev_large;
                opt.secondary=mp.tp2?mp.dev_small:-1;
            } else {
                mo.tp2=opt.secondary>=0;
                mo.dev_large=opt.primary;
                mo.dev_small=opt.secondary;
                mo.max_batch=opt.batch;
                mo.ratio_small=opt.dense_ratio_small.value_or(mo.ratio_small);
            }
            auto mg=w.fitq?muse_fitq_backend(std::move(mo)):muse_glimmer_backend(std::move(mo));
            mg->load(w,p);
            MusePlan actual;
            actual.fitq=w.fitq!=nullptr;
            actual.tp2=mo.tp2;
            actual.ratio_small=mo.tp2?mo.ratio_small:1.0;
            resolved.backend=actual;
            delegated=std::move(mg);
            return;
        }
        else if(family=="nemochonk-nano-95b") {
            NemoChonkOptions no;
            no.inference=opt;
            no.cpu_threads=opt.threads;
            if(placement) {
                const auto& np=std::get<NemoChonkPlan>(placement->backend);
                no.cpu_set=placement->cpu.cpu_set;
                no.gpu_primary=np.gpu_ids.front();
                no.gpu_secondary=np.gpu_ids.size()>1?np.gpu_ids[1]:-1;
                no.vram_reserve_primary=np.vram_reserve_primary;
                no.vram_reserve_secondary=np.vram_reserve_secondary;
                no.expert_cache_primary=np.expert_cache_primary;
                no.expert_cache_secondary=np.expert_cache_secondary;
                no.expert_pin=np.expert_pin_bytes;
                no.max_batch=np.max_batch;
                opt.primary=no.gpu_primary;
                opt.secondary=no.gpu_secondary;
            } else {
                no.gpu_primary=opt.primary;
                no.gpu_secondary=opt.secondary;
                no.max_batch=opt.batch;
            }
            auto nc=nemochonk_backend(std::move(no));
            nc->load(w,p);
            NemoChonkPlan actual;
            actual.gpu_ids.push_back(no.gpu_primary);
            if (nc->active_secondary()>=0) actual.gpu_ids.push_back(nc->active_secondary());
            actual.expert_cache_primary=no.expert_cache_primary;
            actual.expert_cache_secondary=actual.gpu_ids.size()>1?no.expert_cache_secondary:0;
            actual.expert_pin_bytes=no.expert_pin;
            resolved.backend=std::move(actual);
            delegated=std::move(nc);
            return;
        }
        else if(family=="generic-dense") {
            GenericDenseOptions go;
            go.inference=opt;
            if(placement) {
                const auto& gp=std::get<GenericDensePlan>(placement->backend);
                go.tp2=gp.tp2;
                go.host_embd=gp.host_embd;
                go.dev_small=gp.dev_small;
                go.dev_large=gp.dev_large;
                go.ratio_small=gp.ratio_small;
                go.vram_reserve_large=gp.vram_reserve_large;
                go.vram_reserve_small=gp.vram_reserve_small;
                go.max_batch=gp.max_batch;
                opt.primary=gp.dev_large;
                opt.secondary=gp.tp2?gp.dev_small:-1;
            } else {
                go.tp2=opt.secondary>=0;
                go.dev_large=opt.primary;
                go.dev_small=opt.secondary;
                go.max_batch=opt.batch;
                go.ratio_small=opt.dense_ratio_small.value_or(go.ratio_small);
            }
            auto gd=generic_dense_backend(std::move(go));
            gd->load(w,p);
            GenericDensePlan actual;
            actual.tp2=gd->active_secondary()>=0;
            actual.ratio_small=actual.tp2?go.ratio_small:1.0;
            actual.host_embd=go.tp2 || (go.host_embd && !dense_desc(w).tied_output);
            resolved.backend=actual;
            delegated=std::move(gd);
            return;
        }
        else if(family=="inkling-2-mini") {
            PlacementPlan manual;
            if(!placement) {
                UserRequest request;
                request.primary=opt.primary;
                request.secondary=opt.secondary;
                request.context=opt.context;
                request.max_batch=opt.batch;
                request.threads=opt.threads;
                manual=make_plan(hardware(),nullptr,w,request);
                if(!manual.runnable) throw std::runtime_error(manual.rationale.empty()?"the model does not fit":manual.rationale.front());
            }
            auto options=inkling2_options(opt,placement?*placement:manual);
            opt.primary=options.inference.primary;
            opt.secondary=options.inference.secondary;
            resolved.backend=options.plan;
            auto ik=inkling2_backend(std::move(options));
            ik->load(w,p);
            delegated=std::move(ik);
            return;
        }
        else throw std::invalid_argument(unsupported_model(w.model));
        if(!s->vocab) throw std::runtime_error("empty vocabulary");
        state=std::move(s);
    }
    size_t vocab() const override { return delegated?delegated->vocab():state?state->vocab:0; }
    int active_secondary() const override { return delegated?delegated->active_secondary():opt.secondary; }
    void describe_split(PlacementPlan& out) const override {
        out.backend=resolved.backend;
        if (delegated) delegated->describe_split(out);
        if (state) state->describe_split(out);
    }
    std::unique_ptr<Session> create_session(std::uint32_t context) override {
        if(delegated) return delegated->create_session(context);
        if(!state || !context || context>opt.context || state.use_count()!=1)
            throw std::logic_error("one active session, within loaded context, required");
        state->limit=context;
        return std::make_unique<Sequence>(state);
    }
};
}
std::unique_ptr<ModelBackend> native_backend(InferenceOptions options) {
    return std::make_unique<Native>(options);
}
std::unique_ptr<ModelBackend> native_backend(InferenceOptions options, const PlacementPlan& plan) {
    return std::make_unique<Native>(options,plan);
}
}

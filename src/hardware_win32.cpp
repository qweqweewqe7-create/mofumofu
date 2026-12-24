#include <rdna4/hardware.hpp>

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <map>
#include <tuple>
#include <vector>

#if defined(RDNA4_HARDWARE_HIP)
#include <dxgi1_4.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <wrl/client.h>
#include <hip/hip_runtime_api.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <string_view>
#endif

namespace rdna4 {
namespace {

using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
using Processor = std::pair<WORD, DWORD>;
constexpr auto record_header = offsetof(Record, Processor);

std::vector<std::byte> topology_buffer(LOGICAL_PROCESSOR_RELATIONSHIP kind) {
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(kind, nullptr, &bytes);
    while (bytes) {
        std::vector<std::byte> storage(bytes);
        auto* buffer = reinterpret_cast<Record*>(storage.data());
        if (!GetLogicalProcessorInformationEx(kind, buffer, &bytes)) {
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER) continue;
            return {};
        }
        storage.resize(bytes);
        return storage;
    }
    return {};
}

template<class Visit>
bool topology_records(std::span<const std::byte> raw, LOGICAL_PROCESSOR_RELATIONSHIP kind, Visit visit) {
    for (std::size_t pos = 0; pos < raw.size();) {
        const auto* address = raw.data() + pos;
        if (raw.size() - pos < record_header ||
            reinterpret_cast<std::uintptr_t>(address) % alignof(Record)) return false;
        const auto& record = *reinterpret_cast<const Record*>(address);
        if (record.Relationship != kind || record.Size < record_header ||
            record.Size > raw.size() - pos || !visit(record)) return false;
        pos += record.Size;
    }
    return true;
}

template<class Visit>
void processors_in(const GROUP_AFFINITY& affinity, Visit visit) {
    auto mask = affinity.Mask;
    while (mask != 0) {
        visit(Processor{affinity.Group, static_cast<DWORD>(std::countr_zero(mask))});
        mask &= mask - 1;
    }
}

} // namespace

CpuTopology detail::parse_windows_topology(std::span<const std::byte> cores, std::span<const std::byte> caches) {
    std::map<Processor, std::uint8_t> l3;
    unsigned next_domain = 0;
    const bool caches_ok = topology_records(caches, RelationCache, [&](const Record& record) {
        constexpr auto header = record_header + offsetof(CACHE_RELATIONSHIP, GroupMask);
        if (record.Size < header + sizeof(GROUP_AFFINITY)) return false;
        const auto& cache = record.Cache;
        if (cache.Level != 3 || cache.Type != CacheUnified) return true;
        // Earlier Windows returned a single GroupMask and zero in the reserved
        // bytes now used for GroupCount. Read all masks when the latter is present.
        const WORD count = cache.GroupCount ? cache.GroupCount : 1;
        if (count > (record.Size - header) / sizeof(GROUP_AFFINITY)) return false;
        if (next_domain >= std::numeric_limits<std::uint8_t>::max()) return false;
        const auto domain = static_cast<std::uint8_t>(next_domain++);
        const auto* masks = reinterpret_cast<const GROUP_AFFINITY*>(
            reinterpret_cast<const std::byte*>(&record) + header);
        for (WORD i = 0; i < count; ++i)
            processors_in(masks[i], [&](Processor p) { l3.emplace(p, domain); });
        return true;
    });
    if (!caches_ok) {
        l3.clear();
        next_domain = 0;
    }

    CpuTopology topo{};
    topo.l3_domains = next_domain;
    std::vector<std::uint8_t> classes;
    const bool cores_ok = topology_records(cores, RelationProcessorCore, [&](const Record& record) {
        constexpr auto header = record_header + offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
        if (record.Size < header + sizeof(GROUP_AFFINITY)) return false;
        const auto& core = record.Processor;
        if (core.GroupCount == 0 || core.GroupCount > (record.Size - header) / sizeof(GROUP_AFFINITY))
            return false;
        const auto* masks = reinterpret_cast<const GROUP_AFFINITY*>(
            reinterpret_cast<const std::byte*>(&record) + header);
        bool sibling = false;
        for (WORD i = 0; i < core.GroupCount; ++i) {
            processors_in(masks[i], [&](Processor p) {
                auto cache = l3.find(p);
                CoreInfo info{};
                info.group = p.first;
                info.logical = p.second;
                info.efficiency_class = core.EfficiencyClass;
                info.smt_sibling = sibling;
                info.physical = static_cast<std::uint32_t>(classes.size());
                if (cache != l3.end()) info.l3_domain = cache->second;
                topo.cores.push_back(info);
                sibling = true;
            });
        }
        if (!sibling) return false;
        classes.push_back(core.EfficiencyClass);
        return true;
    });
    if (!cores_ok || classes.empty()) return {};
    topo.logical = static_cast<unsigned>(topo.cores.size());
    topo.physical = static_cast<unsigned>(classes.size());
    const auto fastest = *std::max_element(classes.begin(), classes.end());
    topo.p_cores = static_cast<unsigned>(std::count(classes.begin(), classes.end(), fastest));
    topo.e_cores = topo.physical - topo.p_cores;
    std::sort(topo.cores.begin(), topo.cores.end(), [](const CoreInfo& a, const CoreInfo& b) {
        return std::tie(a.group, a.logical) < std::tie(b.group, b.logical);
    });
    return topo;
}

namespace {
#if defined(RDNA4_HARDWARE_HIP)
using Microsoft::WRL::ComPtr;

bool same_luid(const LUID& a, const LUID& b) {
    return a.LowPart == b.LowPart && a.HighPart == b.HighPart;
}

struct Adapter {
    ComPtr<IDXGIAdapter1> dxgi;
    LUID luid{};
    D3DKMT_ADAPTERADDRESS pci{};
    bool has_pci{};
};

std::vector<Adapter> amd_adapters() {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return {};
    std::vector<Adapter> adapters;
    for (UINT i = 0;; ++i) {
        Adapter adapter;
        if (FAILED(factory->EnumAdapters1(i, &adapter.dxgi))) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter.dxgi->GetDesc1(&desc)) || desc.VendorId != 0x1002 ||
            (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) continue;
        adapter.luid = desc.AdapterLuid;
        D3DKMT_OPENADAPTERFROMLUID open{};
        open.AdapterLuid = adapter.luid;
        if (D3DKMTOpenAdapterFromLuid(&open) == 0) {
            D3DKMT_QUERYADAPTERINFO query{};
            query.hAdapter = open.hAdapter;
            query.Type = KMTQAITYPE_ADAPTERADDRESS;
            query.pPrivateDriverData = &adapter.pci;
            query.PrivateDriverDataSize = sizeof(adapter.pci);
            adapter.has_pci = D3DKMTQueryAdapterInfo(&query) == 0;
            D3DKMT_CLOSEADAPTER close{open.hAdapter};
            D3DKMTCloseAdapter(&close);
        }
        adapters.push_back(std::move(adapter));
    }
    return adapters;
}

const Adapter* match_adapter(const std::vector<Adapter>& adapters, const hipDeviceProp_t& prop,
                             std::string_view bus, unsigned& node) {
    static_assert(sizeof(LUID) == sizeof(prop.luid));
    LUID luid{};
    std::memcpy(&luid, prop.luid, sizeof(luid));
    if (luid.LowPart || luid.HighPart) {
        for (const auto& adapter : adapters) {
            if (!same_luid(adapter.luid, luid)) continue;
            const unsigned mask = prop.luidDeviceNodeMask;
            node = mask ? std::countr_zero(mask) : 0;
            return &adapter;
        }
    }

    // D3DKMT has no PCI domain. Accept only an unambiguous B:D:F in domain 0.
    const Adapter* match = nullptr;
    if (prop.pciDomainID != 0) return nullptr;
    const auto dot = bus.rfind('.');
    if (dot == std::string_view::npos) return nullptr;
    unsigned function{};
    const auto parsed = std::from_chars(bus.data() + dot + 1, bus.data() + bus.size(), function, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != bus.data() + bus.size()) return nullptr;
    for (const auto& adapter : adapters) {
        if (!adapter.has_pci || adapter.pci.BusNumber != static_cast<unsigned>(prop.pciBusID) ||
            adapter.pci.DeviceNumber != static_cast<unsigned>(prop.pciDeviceID) ||
            adapter.pci.FunctionNumber != function) continue;
        if (match) return nullptr;
        match = &adapter;
    }
    return match;
}

void query_dxgi(GpuInfo& result, const Adapter& adapter, unsigned node) {
    ComPtr<IDXGIAdapter3> dxgi3;
    DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
    if (SUCCEEDED(adapter.dxgi.As(&dxgi3))) {
        if (SUCCEEDED(dxgi3->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
            result.wddm_budget = memory.Budget;
            result.wddm_usage = memory.CurrentUsage;
            result.wddm_known = true;
        }
        DXGI_QUERY_VIDEO_MEMORY_INFO shared{};
        if (SUCCEEDED(dxgi3->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared))) {
            result.wddm_shared_budget = shared.Budget;
            result.wddm_shared_usage = shared.CurrentUsage;
            result.wddm_shared_known = true;
        }
    }
    if (!result.wddm_shared_known) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter.dxgi->GetDesc1(&desc)) && desc.SharedSystemMemory) {
            result.wddm_shared_budget = desc.SharedSystemMemory;
            result.wddm_shared_usage = 0;
            result.wddm_shared_known = true;
        }
    }
    LARGE_INTEGER version{};
    if (SUCCEEDED(adapter.dxgi->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version)))
        result.driver_version = static_cast<std::uint64_t>(version.QuadPart);
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIOutput> output;
        const HRESULT status = adapter.dxgi->EnumOutputs(i, &output);
        if (status == DXGI_ERROR_NOT_FOUND) {
            result.display_known = true;
            break;
        }
        DXGI_OUTPUT_DESC desc{};
        if (FAILED(status) || FAILED(output->GetDesc(&desc))) break;
        if (desc.AttachedToDesktop) {
            result.drives_display = result.display_known = true;
            break;
        }
    }
}

void read_gpus(HardwareProfile& profile) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return;
    const auto adapters = amd_adapters();
    struct RestoreDevice {
        int ordinal{-1};
        ~RestoreDevice() { if (ordinal >= 0) (void)hipSetDevice(ordinal); }
    } previous;
    if (hipGetDevice(&previous.ordinal) != hipSuccess) previous.ordinal = -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
        GpuInfo gpu{};
        gpu.arch = prop.gcnArchName;
        gpu.arch = gpu.arch.substr(0, gpu.arch.find(':'));
        if (gpu.arch != "gfx1200" && gpu.arch != "gfx1201") continue;
        gpu.hip_ordinal = i;
        gpu.name = prop.name;
        char bus[32]{};
        if (hipDeviceGetPCIBusId(bus, sizeof(bus), i) == hipSuccess) gpu.pci_bus = bus;
        gpu.vram_total = prop.totalGlobalMem;
        unsigned node = 0;
        if (const auto* adapter = match_adapter(adapters, prop, gpu.pci_bus, node)) {
            query_dxgi(gpu, *adapter, node);
            if (gpu.pci_bus.empty() && adapter->has_pci && prop.pciDomainID >= 0) {
                std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.%x", unsigned(prop.pciDomainID),
                              adapter->pci.BusNumber, adapter->pci.DeviceNumber, adapter->pci.FunctionNumber);
                gpu.pci_bus = bus;
            }
        }
        if (previous.ordinal >= 0 && hipSetDevice(i) == hipSuccess) {
            std::size_t free_bytes{}, total_bytes{};
            if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) gpu.vram_free = free_bytes;
        }
        profile.gpus.push_back(std::move(gpu));
    }
}
#endif
} // namespace

HardwareProfile hardware_windows_host() {
    HardwareProfile profile{};
    profile.cpu = detect_cpu();
    profile.topo = detail::parse_windows_topology(topology_buffer(RelationProcessorCore),
                                                  topology_buffer(RelationCache));
    profile.threads = profile.topo.logical ? profile.topo.logical : GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) {
        profile.total_ram = memory.ullTotalPhys;
        profile.available_ram = memory.ullAvailPhys;
        profile.available_commit = memory.ullAvailPageFile; // Commit available to this process.
        profile.commit_limit = memory.ullTotalPageFile;
    }
    ULONGLONG installed_kib{};
    if (GetPhysicallyInstalledSystemMemory(&installed_kib)) profile.installed_ram = installed_kib * 1024;
    return profile;
}

HardwareProfile hardware() {
    auto profile = hardware_windows_host();
#if defined(RDNA4_HARDWARE_HIP)
    read_gpus(profile);
#endif
    return profile;
}

} // namespace rdna4

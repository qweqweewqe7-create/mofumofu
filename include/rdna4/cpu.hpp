#pragma once
// rdna4 CPU 기능 감지 (C++20, 헤더 전용)
// 지원: MSVC x64, GCC/Clang x86_64. 그 외 플랫폼은 모든 값 false.

#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)
  #include <intrin.h>
  #include <immintrin.h>
  #define RDNA4_CPUID_MSVC 1
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  #include <cpuid.h>
  #define RDNA4_CPUID_GNU 1
#endif

namespace rdna4 {

struct CpuCaps {
    bool avx2 = false, fma = false, avx_vnni = false;
    bool avx512f = false, avx512bw = false, avx512vl = false, avx512dq = false;
    bool avx512vnni = false, vbmi = false;
};

namespace detail {
constexpr bool bit(unsigned v, unsigned n) noexcept { return ((v >> n) & 1u) != 0; }

struct Regs { unsigned a = 0, b = 0, c = 0, d = 0; };

inline Regs cpuid(unsigned leaf, unsigned sub) noexcept {
    Regs r;
#if defined(RDNA4_CPUID_MSVC)
    int v[4]{};
    __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
    r = {static_cast<unsigned>(v[0]), static_cast<unsigned>(v[1]),
         static_cast<unsigned>(v[2]), static_cast<unsigned>(v[3])};
#elif defined(RDNA4_CPUID_GNU)
    __cpuid_count(leaf, sub, r.a, r.b, r.c, r.d);
#else
    (void)leaf; (void)sub;
#endif
    return r;
}

// OSXSAVE 확인 후에만 호출할 것
inline unsigned long long xgetbv0() noexcept {
#if defined(RDNA4_CPUID_MSVC)
    return _xgetbv(0);
#elif defined(RDNA4_CPUID_GNU)
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));  // -mxsave 불필요
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#else
    return 0;
#endif
}
} // namespace detail

// 순수 함수: 테스트용. CPUID 레지스터 값과 XCR0로부터 기능 판정.
inline CpuCaps decode_cpu(unsigned leaf1_ecx, unsigned leaf7_ebx, unsigned leaf7_ecx,
                          unsigned leaf71_eax, unsigned long long xcr0) noexcept {
    using detail::bit;
    CpuCaps c;

    const bool osxsave = bit(leaf1_ecx, 27);
    if (!osxsave) return c;                                       // XCR0 신뢰 불가

    constexpr unsigned long long kYmm = 0x6;                      // XMM | YMM
    constexpr unsigned long long kZmm = 0xE6;                     // + opmask | ZMM_Hi256 | Hi16_ZMM
    const bool os_avx    = (xcr0 & kYmm) == kYmm;
    const bool os_avx512 = (xcr0 & kZmm) == kZmm;

    const bool avx = os_avx && bit(leaf1_ecx, 28);
    if (!avx) return c;

    c.fma      = bit(leaf1_ecx, 12);
    c.avx2     = bit(leaf7_ebx, 5);
    c.avx_vnni = bit(leaf71_eax, 4);

    c.avx512f = os_avx512 && bit(leaf7_ebx, 16);
    if (c.avx512f) {
        c.avx512dq   = bit(leaf7_ebx, 17);
        c.avx512bw   = bit(leaf7_ebx, 30);
        c.avx512vl   = bit(leaf7_ebx, 31);
        c.vbmi       = bit(leaf7_ecx, 1);
        c.avx512vnni = bit(leaf7_ecx, 11);
    }
    return c;
}

inline CpuCaps detect_cpu() noexcept {
#if defined(RDNA4_CPUID_MSVC) || defined(RDNA4_CPUID_GNU)
    const unsigned max_leaf = detail::cpuid(0, 0).a;
    if (max_leaf < 1) return {};

    const unsigned l1_ecx = detail::cpuid(1, 0).c;

    unsigned l7_ebx = 0, l7_ecx = 0, l71_eax = 0;
    if (max_leaf >= 7) {
        const detail::Regs l7 = detail::cpuid(7, 0);
        l7_ebx = l7.b;
        l7_ecx = l7.c;
        if (l7.a >= 1) l71_eax = detail::cpuid(7, 1).a;          // 최대 서브리프 확인
    }

    const unsigned long long xcr0 = detail::bit(l1_ecx, 27) ? detail::xgetbv0() : 0ull;
    return decode_cpu(l1_ecx, l7_ebx, l7_ecx, l71_eax, xcr0);
#else
    return {};
#endif
}

} // namespace rdna4

#undef RDNA4_CPUID_MSVC
#undef RDNA4_CPUID_GNU

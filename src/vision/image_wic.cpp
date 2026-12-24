// Pictures the built-in decoder does not know, WebP above all, through the codecs installed in Windows.
#include "image_system.hpp"
#include <algorithm>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

namespace rdna4 {
std::optional<SystemImage> decode_with_system(std::span<const std::byte> file, std::uint64_t max_pixels) {
    using Microsoft::WRL::ComPtr;
    struct Com {
        HRESULT result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        ~Com() { if (SUCCEEDED(result)) CoUninitialize(); }
    } com;
    ComPtr<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)))) return {};
    ComPtr<IWICStream> stream;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    SystemImage out;
    if (FAILED(factory->CreateStream(&stream)) ||
        FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(reinterpret_cast<const BYTE*>(file.data())), DWORD(file.size()))) ||
        FAILED(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand, &decoder)) ||
        FAILED(decoder->GetFrame(0, &frame)) || FAILED(frame->GetSize(&out.width, &out.height)))
        return {};
    if (!out.width || !out.height || std::uint64_t(out.width) * out.height > max_pixels) return out;
    ComPtr<IWICFormatConverter> converter;
    if (FAILED(factory->CreateFormatConverter(&converter)) ||
        FAILED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0,
                                     WICBitmapPaletteTypeCustom)))
        return {};
    out.rgba.resize(std::size_t(out.width) * out.height * 4);
    // Rows in blocks: one call takes at most 4 GiB.
    constexpr UINT block = 1024;
    for (UINT y = 0; y < out.height; y += block) {
        const WICRect rows{0, INT(y), INT(out.width), INT(std::min(block, out.height - y))};
        if (FAILED(converter->CopyPixels(&rows, out.width * 4, UINT(std::size_t(rows.Height) * out.width * 4),
                                         out.rgba.data() + std::size_t(y) * out.width * 4)))
            return {};
    }
    return out;
}
} // namespace rdna4

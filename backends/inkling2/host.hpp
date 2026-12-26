#pragma once
// Host side of the HIP engine.
#include "experts_cpu.hpp"

#include <rdna4/runtime/host_objects.hpp>

namespace rdna4::inkling2 {
using runtime::check;
using runtime::DeviceMemory;
using runtime::Event;
using runtime::MappedFile;
using runtime::Pinned;
using runtime::Workers;
} // namespace rdna4::inkling2

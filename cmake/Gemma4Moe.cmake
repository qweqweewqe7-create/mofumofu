# Gemma 4 26B A4B MoE backend (backends/gemma4moe) and its CPU unit test.
#
# Included from cmake/Backends.cmake after rdna_inference and gemma_backend exist (it reuses the dense attention,
# norm and Q4_0 kernels of backends/gemma4 and the offload `flags` of cmake/Calibration.cmake).
#   gemma4moe_host     loader, budget math and CPU Q4_0 x Q8_0 expert kernels (no HIP)
#   gemma4moe_backend  HIP engine + MoE kernels, linked into rdna_inference
#   gemma4moe_cpu_test CTest "gemma4moe_cpu": GGUF header parsing, VRAM partition math, CPU ISA parity
include_guard(GLOBAL)
get_filename_component(_g4m_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_g4m "${_g4m_root}/backends/gemma4moe")
set(RDNA4_G4MOE_TEST_MODEL ""
  CACHE FILEPATH "Real Gemma 26B A4B GGUF whose header the CPU test parses when present")

add_library(gemma4moe_host OBJECT "${_g4m}/loader.cpp" "${_g4m}/cpu_q4_0.cpp")
target_compile_features(gemma4moe_host PUBLIC cxx_std_20)
target_include_directories(gemma4moe_host PUBLIC "${_g4m_root}/include")
target_compile_definitions(gemma4moe_host PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
target_compile_options(gemma4moe_host PRIVATE -Wall -Wextra)

set(_g4m_hip "${_g4m}/kernels.hip" "${_g4m}/engine.hip")
set_source_files_properties(${_g4m_hip} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-fno-gpu-rdc")
set(_g4m_blocks "${_g4m}/block_experts.hip")
set_source_files_properties(${_g4m_blocks} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffp-contract=off;-fno-gpu-rdc")
add_library(gemma4moe_backend STATIC ${_g4m_hip} ${_g4m_blocks} "${_g4m}/backend.cpp" $<TARGET_OBJECTS:gemma4moe_host>)
target_compile_features(gemma4moe_backend PUBLIC cxx_std_20)
target_include_directories(gemma4moe_backend PUBLIC "${_g4m_root}/include")
# gemma_backend provides g4::GGUFFile and the dense kernels (and the HIP usage requirements).
target_link_libraries(gemma4moe_backend PUBLIC gemma_backend hip::host)
target_link_options(gemma4moe_backend INTERFACE ${flags})

target_sources(rdna_inference PRIVATE "${_g4m_root}/src/backend_gemma_moe.cpp")
target_link_libraries(rdna_inference PRIVATE gemma4moe_backend)

if(BUILD_TESTING)
  # The shared block kernels and the experts of every format against the CPU decoder (CTest "block_kernels_gpu").
  # Exit code 77, a skip, without a GPU.
  add_executable(block_kernels_gpu_test "${_g4m_root}/tests/block_kernels_gpu_test.cpp")
  target_link_libraries(block_kernels_gpu_test PRIVATE gemma4moe_backend)
  add_test(NAME block_kernels_gpu COMMAND block_kernels_gpu_test)
  set_tests_properties(block_kernels_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 RUN_SERIAL TRUE)
  if(mofu_rocm_env)
    set_tests_properties(block_kernels_gpu PROPERTIES ENVIRONMENT_MODIFICATION "${mofu_rocm_env}")
  endif()
  add_executable(gemma4moe_cpu_test "${_g4m_root}/tests/gemma4moe_cpu_test.cpp"
    $<TARGET_OBJECTS:gemma4moe_host> "${_g4m_root}/backends/gemma4/gguf.cpp")
  target_compile_features(gemma4moe_cpu_test PRIVATE cxx_std_20)
  target_include_directories(gemma4moe_cpu_test PRIVATE "${_g4m_root}/include")
  target_compile_definitions(gemma4moe_cpu_test PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS
    "G4MOE_TEST_MODEL=\"${RDNA4_G4MOE_TEST_MODEL}\"")
  target_compile_options(gemma4moe_cpu_test PRIVATE -Wall -Wextra)
  add_test(NAME gemma4moe_cpu COMMAND gemma4moe_cpu_test)
endif()

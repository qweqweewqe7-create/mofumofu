set(g backends/gemma4)
set(d backends/deepseek41)
set(gpu_g ${g}/engine.hip ${g}/kernels_fast.hip ${g}/kernels_ref.hip)
set(gpu_d ${d}/gpu_kernels.hip ${d}/gpu_iq_kernels.hip ${d}/gpu_wmma.hip ${d}/gpu_wmma_experts.hip)
set_source_files_properties(${gpu_g} ${gpu_d} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-fno-gpu-rdc")
set_property(SOURCE ${gpu_g} APPEND PROPERTY COMPILE_OPTIONS -ffast-math)
# No -ffast-math: the rows of a step get the same bits whatever their number is.
set_source_files_properties(${g}/kernels_blocks.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffp-contract=off;-fno-gpu-rdc")
add_library(gemma_backend STATIC ${gpu_g} ${g}/kernels_blocks.hip ${g}/c_api.cpp ${g}/gguf.cpp)
target_include_directories(gemma_backend PUBLIC include)
# The engine times its prefill kernels with the autotuner of rdna4 (--autotune).
target_link_libraries(gemma_backend PUBLIC rdna4)
if(WIN32)
  set(d_platform ${d}/platform_win32.cpp)
else()
  set(d_platform ${d}/platform_posix.cpp)
endif()
add_library(deepseek_backend STATIC ${gpu_d} ${d_platform}
  ${d}/expert_tiers.cpp ${d}/drafter.cpp ${d}/gguf.cpp ${d}/model_config.cpp
  ${d}/multi_gpu.cpp ${d}/quant_types.cpp ${d}/cpu_experts_avx512.cpp
  ${d}/cpu_experts_avx2.cpp ${d}/cpu_experts_avxvnni.cpp ${d}/cpu_experts_scalar_q8k.cpp
  ${d}/cpu_experts.cpp ${d}/cpu_experts_prefill.cpp ${d}/engine.cpp
  ${d}/engine_batch.cpp ${d}/engine_prefill.cpp ${d}/expert_stager.cpp ${d}/prefill_streamer.cpp)
target_include_directories(deepseek_backend PRIVATE include)
# CPU expert kernel tables (cpu_experts_isa.hpp): one translation unit per ISA, selected at runtime by
# CPUID + XGETBV in the baseline cpu_experts_scalar_q8k.cpp (no ISA flags there).
set_source_files_properties(${d}/cpu_experts_avx512.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vbmi;-mavx512vnni;-mavx512vpopcntdq;-mavx512bitalg;-mf16c"
  COMPILE_DEFINITIONS DSV41_BUILD_AVX512=1)
set_source_files_properties(${d}/cpu_experts_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mbmi2")
set_source_files_properties(${d}/cpu_experts_avxvnni.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mbmi2;-mavxvnni")
if(WIN32)
  target_link_libraries(deepseek_backend PRIVATE dxgi advapi32)
endif()
foreach(target gemma_backend deepseek_backend)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_link_libraries(${target} PUBLIC hip::host)
  target_compile_definitions(${target} PUBLIC __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
endforeach()
add_library(rdna_inference STATIC src/inference.cpp src/backend_gemma.cpp src/backend_deepseek.cpp)
target_sources(rdna_inference PRIVATE src/backend_gemma_spec.cpp)
target_link_libraries(rdna_inference PUBLIC rdna4 gemma_backend deepseek_backend)
include(cmake/Fitq.cmake)
include(cmake/MuseGlimmer.cmake)
include(cmake/NemoChonk.cmake)
target_link_libraries(rdna_inference PRIVATE muse_glimmer_backend nemochonk_backend)
# Standard dense GGUF decoders (llama / qwen2 / qwen3 / mistral) on the shared runtime + kernels.
include(cmake/GenericDecoder.cmake)
target_link_libraries(rdna_inference PRIVATE generic_decoder_backend)
include(cmake/Qwen4Exp.cmake)
target_link_libraries(rdna_inference PRIVATE qwen4exp_backend)
# Gemma 4 26B A4B MoE (backends/gemma4moe): adds its adapter source and library to rdna_inference.
include(cmake/Gemma4Moe.cmake)
# Inkling-2-Mini (backends/inkling2). Its host parts are in rdna4.
include(cmake/Inkling2.cmake)
target_link_libraries(rdna_inference PRIVATE inkling2_backend)
# Qwen3.5 dense and MoE hybrids (backends/qwen35).
include(cmake/Qwen35.cmake)
target_link_libraries(rdna_inference PRIVATE qwen35_backend)
target_compile_definitions(rdna_inference PRIVATE MOFU_QWEN35_HIP)
# Image encoders (mmproj GGUF) for the models with image input.
set_source_files_properties(backends/vision/kernels.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
add_library(vision_backend STATIC backends/vision/kernels.hip backends/vision/weights.cpp
  backends/vision/encoder.cpp backends/vision/prenorm.cpp backends/vision/gemma.cpp)
target_link_libraries(vision_backend PUBLIC rdna4 hip::host)
target_compile_definitions(vision_backend PRIVATE __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
target_link_options(vision_backend INTERFACE ${flags})
add_executable(mofu src/run.cpp)
target_link_libraries(mofu PRIVATE rdna_inference vision_backend)
target_link_options(mofu PRIVATE ${flags})
target_compile_definitions(mofu PRIVATE MOFU_QWEN35_HIP)
# CPU expert ISA tables: Q8_K bytes, superblock integer sums and rel L2 across scalar / AVX2 / AVX-VNNI /
# AVX-512 (each table only where this CPU runs it). CPU only; no GPU or model needed.
add_executable(cpu_experts_isa_test tests/cpu_experts_isa_test.cpp)
target_link_libraries(cpu_experts_isa_test PRIVATE deepseek_backend)
add_test(NAME cpu_experts_isa COMMAND cpu_experts_isa_test)
if(mofu_rocm_env)
  set_tests_properties(cpu_experts_isa PROPERTIES ENVIRONMENT_MODIFICATION "${mofu_rocm_env}")
endif()
if(BUILD_TESTING)
  # The autotuner on the GPU: time_layers_hip and select_kernel over synthetic Q4_K, Q3_K and IQ4_XS matrices (seconds).
  add_executable(autotuner_gpu_test tests/autotuner_gpu_test.cpp)
  target_link_libraries(autotuner_gpu_test PRIVATE gemma_backend)
  target_link_options(autotuner_gpu_test PRIVATE ${flags})
  add_test(NAME autotuner_gpu COMMAND autotuner_gpu_test)
  set_tests_properties(autotuner_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 RUN_SERIAL TRUE)
  if(mofu_rocm_env)
    set_tests_properties(autotuner_gpu PROPERTIES ENVIRONMENT_MODIFICATION "${mofu_rocm_env}")
  endif()
endif()

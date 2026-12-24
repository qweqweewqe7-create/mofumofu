# Generic dense GGUF decoder (llama / qwen2 / qwen3 / mistral) on the shared RDNA4 runtime and kernels:
# g4 GEMV / WMMA + TP2 AllReduce (gemma_backend), Muse fused Q4_K paths (muse_glimmer_backend) and
# its own GEMV for the rest. Include after MuseGlimmer.cmake.
set(gen backends/generic)
set_source_files_properties(${gen}/engine.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
# No -ffast-math on the glue kernels: RoPE needs accurate sinf / cosf at large positions.
set_source_files_properties(${gen}/kernels.hip ${gen}/gemv.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-fno-gpu-rdc")
add_library(generic_decoder_backend STATIC ${gen}/kernels.hip ${gen}/gemv.hip ${gen}/engine.hip)
target_compile_features(generic_decoder_backend PUBLIC cxx_std_20)
target_link_libraries(generic_decoder_backend PUBLIC muse_glimmer_backend gemma_backend rdna4
  hip::host)
target_compile_definitions(generic_decoder_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  add_executable(generic_gemv_gpu_test EXCLUDE_FROM_ALL tests/generic_gemv_gpu_test.cpp)
  target_link_libraries(generic_gemv_gpu_test PRIVATE generic_decoder_backend)
  add_executable(quant_layout_test tests/quant_layout_test.cpp)
  target_compile_features(quant_layout_test PRIVATE cxx_std_20)
  target_compile_options(quant_layout_test PRIVATE -Wall -Wextra)
  target_include_directories(quant_layout_test PRIVATE include)
  add_test(NAME quant_layout COMMAND quant_layout_test)
  # Host-only: the g4 GGUF reader is compiled in directly, so the test never loads the HIP runtime.
  add_executable(generic_decoder_cpu_test tests/generic_decoder_cpu_test.cpp backends/gemma4/gguf.cpp)
  target_compile_features(generic_decoder_cpu_test PRIVATE cxx_std_20)
  target_compile_definitions(generic_decoder_cpu_test PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_compile_options(generic_decoder_cpu_test PRIVATE -Wall -Wextra)
  target_link_libraries(generic_decoder_cpu_test PRIVATE rdna4)
  add_test(NAME generic_decoder_cpu COMMAND generic_decoder_cpu_test)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(generic_decoder_cpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

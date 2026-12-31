set(nc backends/nemochonk)
set(gpu_nc ${nc}/kernels.hip ${nc}/engine.hip)
set_source_files_properties(${gpu_nc} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
# The DFlash-2 drafter kernels and its host quantizers: no -ffast-math (exact RoPE angles at long positions, -INFINITY masks,
# the rounding of the CPU references in dflash_policy.hpp).
set_source_files_properties(${nc}/dflash_kernels.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-fno-gpu-rdc")

# One order of sums: a verification computes several tokens at once, and must get the bits of one at a time.
set_source_files_properties(${nc}/block_experts.hip ${nc}/dense_blocks.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffp-contract=off;-fno-gpu-rdc")

add_library(nemochonk_cpu_mxfp4 STATIC
  ${nc}/mxfp4_cpu.cpp
  ${nc}/mxfp4_cpu_scalar.cpp
  ${nc}/mxfp4_cpu_avx2.cpp
  ${nc}/mxfp4_cpu_avx512.cpp)
set_source_files_properties(${nc}/mxfp4_cpu_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma")
set_source_files_properties(${nc}/mxfp4_cpu_avx512.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni")
target_compile_features(nemochonk_cpu_mxfp4 PUBLIC cxx_std_20)
target_include_directories(nemochonk_cpu_mxfp4 PUBLIC ${nc})

add_library(nemochonk_backend STATIC ${gpu_nc} ${nc}/block_experts.hip ${nc}/dense_blocks.hip ${nc}/dflash_kernels.hip)
target_compile_features(nemochonk_backend PUBLIC cxx_std_20)
target_include_directories(nemochonk_backend PUBLIC ${nc})
# generic_decoder_backend: the Q4_0 / Q8_0 GEMV of the DFlash-2 drafter (backends/generic/gemv.hip).
target_link_libraries(nemochonk_backend PUBLIC nemochonk_cpu_mxfp4 generic_decoder_backend gemma_backend qwen4exp_backend rdna4 hip::host)
target_compile_definitions(nemochonk_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  # Experts of every format against the CPU decoder. Needs a GPU, so it is not part of ctest.
  add_executable(nemochonk_blocks_gpu_test EXCLUDE_FROM_ALL tests/nemochonk_blocks_gpu_test.cpp)
  target_link_libraries(nemochonk_blocks_gpu_test PRIVATE nemochonk_backend)

  add_executable(nemochonk_cpu_test tests/nemochonk_cpu_test.cpp)
  target_compile_features(nemochonk_cpu_test PRIVATE cxx_std_20)
  target_include_directories(nemochonk_cpu_test PRIVATE ${nc})
  target_link_libraries(nemochonk_cpu_test PRIVATE nemochonk_cpu_mxfp4 rdna4)
  add_test(NAME nemochonk_cpu COMMAND nemochonk_cpu_test)
  if(mofu_rocm_env)
    set_tests_properties(nemochonk_cpu PROPERTIES
      ENVIRONMENT_MODIFICATION "${mofu_rocm_env}")
  endif()

  add_executable(nemochonk_verify_gpu_test EXCLUDE_FROM_ALL tests/nemochonk_verify_gpu_test.cpp)
  target_compile_features(nemochonk_verify_gpu_test PRIVATE cxx_std_20)
  target_link_libraries(nemochonk_verify_gpu_test PRIVATE nemochonk_backend rdna_inference)

  add_executable(nemochonk_df2_gpu_test EXCLUDE_FROM_ALL tests/nemochonk_df2_gpu_test.cpp)
  target_compile_features(nemochonk_df2_gpu_test PRIVATE cxx_std_20)
  target_link_libraries(nemochonk_df2_gpu_test PRIVATE nemochonk_backend rdna_inference)
endif()

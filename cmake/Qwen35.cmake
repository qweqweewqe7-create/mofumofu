# Qwen3.5 hybrids (backends/qwen35): the dense qwen35 and the routed qwen35moe, and their GPU test.
#
# rdna4 already has the host parts: manifest, planner and prompts. MOFU_QWEN35_HIP tells the callers that the engine is there.
set(q35 backends/qwen35)
set(gpu_q35 ${q35}/decode.hip ${q35}/prefill.hip)
set_source_files_properties(${gpu_q35} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
add_library(qwen35_backend STATIC ${gpu_q35} ${q35}/engine.cpp)
target_compile_features(qwen35_backend PUBLIC cxx_std_20)
target_link_libraries(qwen35_backend PUBLIC gemma_backend rdna4 hip::host)
target_compile_definitions(qwen35_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  # Kernels against the CPU, then both models against the FP32 reference. Skipped without a GPU or the models.
  add_executable(qwen35_gpu_test tests/qwen35_gpu_test.cpp)
  target_link_libraries(qwen35_gpu_test PRIVATE rdna_inference qwen35_backend qwen35_reference)
  target_link_options(qwen35_gpu_test PRIVATE ${flags})
  add_test(NAME qwen35_gpu COMMAND qwen35_gpu_test)
  set_tests_properties(qwen35_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1500 RUN_SERIAL TRUE)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(qwen35_gpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

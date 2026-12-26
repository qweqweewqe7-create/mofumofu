# Inkling-2-Mini backend (backends/inkling2) and its GPU test.
#
# rdna4 already has the host parts: schema, reference, CPU experts and the options of a plan. MOFU_INKLING2_HIP drops its
# inkling2_backend(), which only throws, and the one in engine.hip takes its place.
set(ik backends/inkling2)
set(gpu_ik ${ik}/kernels.hip ${ik}/prefill.hip ${ik}/engine.hip)
set_source_files_properties(${gpu_ik} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
add_library(inkling2_backend STATIC ${gpu_ik})
target_compile_features(inkling2_backend PUBLIC cxx_std_20)
target_link_libraries(inkling2_backend PUBLIC gemma_backend rdna4 hip::host)
target_compile_definitions(inkling2_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
target_compile_definitions(rdna4 PRIVATE MOFU_INKLING2_HIP)

if(BUILD_TESTING)
  # Kernels against the CPU, then the released model against the FP32 reference. Skipped without a GPU or the model.
  add_executable(inkling2_gpu_test tests/inkling2_gpu_test.cpp)
  target_link_libraries(inkling2_gpu_test PRIVATE rdna_inference inkling2_backend)
  target_link_options(inkling2_gpu_test PRIVATE ${flags})
  add_test(NAME inkling2_gpu COMMAND inkling2_gpu_test)
  set_tests_properties(inkling2_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1500 RUN_SERIAL TRUE)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(inkling2_gpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

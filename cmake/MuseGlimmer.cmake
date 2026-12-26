set(mg backends/muse_glimmer)
set(gpu_mg ${mg}/kernels.hip ${mg}/engine.hip ${mg}/fitq_engine.hip)
set_source_files_properties(${gpu_mg} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
add_library(muse_glimmer_backend STATIC ${gpu_mg})
target_compile_features(muse_glimmer_backend PUBLIC cxx_std_20)
target_include_directories(muse_glimmer_backend PUBLIC ${mg})
target_link_libraries(muse_glimmer_backend PUBLIC fitq_kernels gemma_backend rdna4 hip::host)
target_compile_definitions(muse_glimmer_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  # Explicit GPU check only. Do not require a device for the CPU test suite.
  add_executable(muse_verify_gpu_test EXCLUDE_FROM_ALL tests/muse_verify_gpu_test.cpp)
  target_link_libraries(muse_verify_gpu_test PRIVATE muse_glimmer_backend)
  add_executable(muse_glimmer_cpu_test tests/muse_glimmer_cpu_test.cpp)
  target_compile_features(muse_glimmer_cpu_test PRIVATE cxx_std_20)
  target_include_directories(muse_glimmer_cpu_test PRIVATE ${mg})
  target_link_libraries(muse_glimmer_cpu_test PRIVATE rdna4)
  add_test(NAME muse_glimmer_cpu COMMAND muse_glimmer_cpu_test)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(muse_glimmer_cpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

# Shared RDNA 4 FITQ 1.0 linear algebra kernels (backends/fitq) and GPU unit test.
set(fq backends/fitq)
set_source_files_properties(${fq}/kernels.hip PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")
add_library(fitq_kernels STATIC ${fq}/kernels.hip)
target_compile_features(fitq_kernels PUBLIC cxx_std_20)
target_include_directories(fitq_kernels PUBLIC include)
target_link_libraries(fitq_kernels PUBLIC rdna4 hip::host)
target_compile_definitions(fitq_kernels PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  add_executable(fitq_gpu_test tests/fitq_gpu_test.cpp)
  target_link_libraries(fitq_gpu_test PRIVATE fitq_kernels rdna4)
  target_link_options(fitq_gpu_test PRIVATE ${flags})
  add_test(NAME fitq_gpu COMMAND fitq_gpu_test)
  set_tests_properties(fitq_gpu PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 RUN_SERIAL TRUE)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(fitq_gpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

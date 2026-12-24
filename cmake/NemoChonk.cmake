set(nc backends/nemochonk)
set(gpu_nc ${nc}/kernels.hip ${nc}/engine.hip)
set_source_files_properties(${gpu_nc} PROPERTIES LANGUAGE CXX
  COMPILE_OPTIONS "-x;hip;${flags};-O3;-ffast-math;-fno-gpu-rdc")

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

add_library(nemochonk_backend STATIC ${gpu_nc})
target_compile_features(nemochonk_backend PUBLIC cxx_std_20)
target_include_directories(nemochonk_backend PUBLIC ${nc})
target_link_libraries(nemochonk_backend PUBLIC nemochonk_cpu_mxfp4 gemma_backend rdna4 hip::host)
target_compile_definitions(nemochonk_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)

if(BUILD_TESTING)
  add_executable(nemochonk_cpu_test tests/nemochonk_cpu_test.cpp)
  target_compile_features(nemochonk_cpu_test PRIVATE cxx_std_20)
  target_include_directories(nemochonk_cpu_test PRIVATE ${nc})
  target_link_libraries(nemochonk_cpu_test PRIVATE nemochonk_cpu_mxfp4 rdna4)
  add_test(NAME nemochonk_cpu COMMAND nemochonk_cpu_test)
  if(RDNA4_ROCM_ROOT)
    set_tests_properties(nemochonk_cpu PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${RDNA4_ROCM_ROOT}/bin")
  endif()
endif()

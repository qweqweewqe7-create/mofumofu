# Qwen4-35B-A3B and Qwen3.8-Flash-Next (qwen4exp) on one RDNA4 GPU. Include after GenericDecoder.cmake.
set(qx backends/qwen4exp)
# No -ffast-math: RoPE needs accurate sinf / cosf at large positions.
set_source_files_properties(${qx}/kernels.hip ${qx}/prefill.hip ${qx}/prefill8.hip ${qx}/block_draft.hip PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;hip;${flags};-O3;-fno-gpu-rdc")
add_library(qwen4exp_backend STATIC ${qx}/kernels.hip ${qx}/prefill.hip ${qx}/prefill8.hip ${qx}/block_draft.hip ${qx}/engine.cpp ${qx}/block_draft.cpp ${qx}/load.cpp ${qx}/memory.cpp ${qx}/peer.cpp ${qx}/prefill.cpp ${qx}/prefill_tune.cpp ${qx}/config.cpp ${qx}/files.cpp ${qx}/backend.cpp)
target_compile_features(qwen4exp_backend PUBLIC cxx_std_20)
target_link_libraries(qwen4exp_backend PUBLIC generic_decoder_backend gemma_backend rdna4 hip::host)
target_compile_definitions(qwen4exp_backend PUBLIC
  __HIP_PLATFORM_AMD__ NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
if(BUILD_TESTING)
  # Token embeddings and experts of every format against the CPU decoder. Needs a GPU, so it is not part of ctest.
  add_executable(qwen4exp_formats_gpu_test EXCLUDE_FROM_ALL tests/qwen4exp_formats_gpu_test.cpp)
  target_link_libraries(qwen4exp_formats_gpu_test PRIVATE qwen4exp_backend)
endif()

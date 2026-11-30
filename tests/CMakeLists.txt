# Unit / differential tests and benchmarks (-DENABLE_TESTS=ON), run with `ctest`.
#
#   test_cpu    analytic CPU tests (activations, IoU/GIoU/DIoU/CIoU + finite-difference gradients,
#               NMS, gemm, im2col/col2im, parser/options, weights round trip)
#   test_gpu    every GPU primitive against its CPU counterpart (GPU builds only)
#   dn_harness  deterministic layer/network dump driver (portable PRNG) used by the differential suite
#   dn_bench    forward latency / throughput benchmark
#
# Optional differential suite against reference dumps: -DDARKNET_GOLDEN_DIR=<dir> compares the forward
# dumps with <dir>/ref_gpu32, a `run_suite.py --gpu` output directory made with a reference build
# (see tests/harness/run_suite.py and compare_suites.py; requires Python 3 with numpy).

# Static library with the same sources/settings as the darknet executable: tests call internal
# (non-exported) functions, which a Windows DLL would not expose.
add_library(darknet_internal STATIC ${sources} ${cuda_sources})
if(ENABLE_CUDA AND XV_CUDNN_SDPA_SRC)   # source properties are per directory: repeat the cuDNN SDPA settings
  set_source_files_properties(${XV_CUDNN_SDPA_SRC} PROPERTIES COMPILE_DEFINITIONS NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING)
  if(NVRTC_INCLUDE_DIR)
    set_source_files_properties(${XV_CUDNN_SDPA_SRC} PROPERTIES INCLUDE_DIRECTORIES ${NVRTC_INCLUDE_DIR})
  endif()
  if(NOT MSVC)
    set_source_files_properties(${XV_CUDNN_SDPA_SRC} PROPERTIES COMPILE_OPTIONS "-Wno-unused-variable;-Wno-unused-function")
  endif()
endif()
foreach(_prop COMPILE_DEFINITIONS INCLUDE_DIRECTORIES COMPILE_OPTIONS LINK_LIBRARIES)
  get_target_property(_v darknet ${_prop})
  if(_v)
    set_property(TARGET darknet_internal PROPERTY ${_prop} ${_v})
  endif()
endforeach()
target_include_directories(darknet_internal PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include ${CMAKE_CURRENT_LIST_DIR}/../src)
if(ENABLE_CUDA)
  set_target_properties(darknet_internal PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()
if(BUILD_AS_CPP)
  set_target_properties(darknet_internal PROPERTIES LINKER_LANGUAGE CXX)
endif()

function(dn_test_exe name src)
  add_executable(${name} ${src})
  target_link_libraries(${name} PRIVATE darknet_internal)
  get_target_property(_defs darknet COMPILE_DEFINITIONS)
  if(_defs)
    target_compile_definitions(${name} PRIVATE ${_defs})
  endif()
  get_target_property(_incs darknet INCLUDE_DIRECTORIES)
  if(_incs)
    target_include_directories(${name} PRIVATE ${_incs})
  endif()
  get_target_property(_libs darknet LINK_LIBRARIES)
  if(_libs)
    target_link_libraries(${name} PRIVATE ${_libs})
  endif()
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/unit)
  target_compile_definitions(${name} PRIVATE DN_TEST_DATA_DIR="${CMAKE_CURRENT_LIST_DIR}/cfg")
  set_target_properties(${name} PROPERTIES LINKER_LANGUAGE CXX)
endfunction()

dn_test_exe(test_cpu ${CMAKE_CURRENT_LIST_DIR}/unit/test_cpu.c)
dn_test_exe(dn_harness ${CMAKE_CURRENT_LIST_DIR}/harness/dn_harness.c)
dn_test_exe(dn_bench ${CMAKE_CURRENT_LIST_DIR}/bench/dn_bench.c)
add_test(NAME unit_cpu COMMAND test_cpu WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
if(ENABLE_CUDA)
  dn_test_exe(test_gpu ${CMAKE_CURRENT_LIST_DIR}/unit/test_gpu.c)
  add_test(NAME unit_gpu COMMAND test_gpu WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  # exact FP32 (no TF32) for the comparisons against CPU references
  set_tests_properties(unit_gpu PROPERTIES LABELS gpu ENVIRONMENT "DARKNET_TF32=0")
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  set(_kind new_cpu)
  set(_gpuflag "")
  if(ENABLE_CUDA)
    set(_kind new_gpu)
    set(_gpuflag --gpu)
  endif()
  # every layer cfg runs (fwd + train) without crashing and leaves a complete dump
  add_test(NAME harness_suite
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/harness/run_suite.py
            --kind ${_kind} ${_gpuflag} --harness $<TARGET_FILE:dn_harness> --out ${CMAKE_CURRENT_BINARY_DIR}/suite_out)
  set_tests_properties(harness_suite PROPERTIES TIMEOUT 3600)
  if(DARKNET_GOLDEN_DIR)
    set(_ref ${DARKNET_GOLDEN_DIR}/ref_gpu32)
    add_test(NAME golden_fwd
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_LIST_DIR}/harness/compare_suites.py ${_ref} ${CMAKE_CURRENT_BINARY_DIR}/suite_out
              --modes fwd --rtol 1e-4 --atol 1e-5
              --skip t_platform_dropout,t_norm_misc,t_iso_reorg3d_rev,t_isonb_reorg3d_rev,t_resample,t_conv_xnor,t_conv_variants,t_iso_conv_coordconv,t_isonb_conv_coordconv)
    set_tests_properties(golden_fwd PROPERTIES DEPENDS harness_suite)
  endif()
endif()

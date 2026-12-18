## CMake settings
# V3.9 required for first-class CUDA support
# V3.17 required for the FindCUDAToolkit package
# V3.18 required for CMAKE_CUDA_ARCHITECTURES
# V3.21 required for first-class HIP support
# V3.23 required for 'all-major' CUDA_ARCHITECTURES
# V3.24 required for native CUDA architecture support
cmake_minimum_required(VERSION 3.24)

## Project settings
project(astaroth)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

## Standards
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)

set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

## Build type
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Global CMake modules
include(CheckLinkerFlag)
include(FetchContent)

## Options
option(2D                          "Compile Astaroth for 2D simulation" OFF)
option(BUILD_ACM                   "Whether to build to the Astaroth Communication Module (ACM)." OFF)
option(BUILD_ADVECTION_EXAMPLE     "Builds hello world example" OFF)
option(BUILD_INTEGRATOR            "Whether to build integrator" OFF)
option(BUILD_MHD_SAMPLES           "Builds MHD samples. Has no effect if BUILD_SAMPLES=OFF." ON)
option(BUILD_MLLIB_SAMPLES         "Builds samples that use cuDNN or MIOpen" OFF)
option(BUILD_SAMPLES               "Builds projects in samples subdirectory." ON)
option(BUILD_SHARED_LIBS           "Build Astaroth as a collection of shared libraries instead of statically built modules" OFF)
option(BUILD_STANDALONE            "Build the standalone_mpi executable to run standard simulation." ON)
option(BUILD_TESTS                 "Builds tests in test subdirectory. Make sure to set DSL_MODULE_DIR and
DSL_MODULE_FILE accordingly and build only a specific test taget." OFF)
option(BUILD_UTILS                 "Builds the utility library" ON)
option(CPU_BUILD                   "To build CPU-only build" OFF)
option(DEBUG_SYNC                  "Whether to sync after all tasks in default ops" OFF)
option(DOUBLE_PRECISION            "Generates double precision code." ON)
option(FFT_ENABLED                 "Whether to enable FFT" OFF)
option(INCLUDE_3RD_PARTIES         "Whether to include 3rd party dependencies" OFF)
option(LAGRANGIAN_GRID             "Use Lagrangian grid instead of Eulerian" OFF)
option(MPI_ENABLED                 "Enables additional functions for MPI communciation." ON)
option(MULTIGPU_ENABLED            "Enables multi-GPU on a single node. Uses peer-to-peer communication instead of MPI. Affects Legacy & Node layers only." ON)
option(PACKED_DATA_TRANSFERS       "Enables kernel for packed data transfers" OFF)
option(PROFILING_ENABLED           "Whether to enable profiling and link to the vendor profiling libraries" ON)
option(RUNTIME_COMPILATION         "Compile version of Astaroth compiled at runtime" OFF)
option(SINGLEPASS_INTEGRATION      "Perform integration in a single pass. Improves performance by ~20% but may introduce slightly larger floating-point arithmetic error than the conventional approach" OFF)
option(SUPPORT_MAJOR_ARCHITECTURES "Compile for all major CUDA architectures supported by the used CUDA SDK" OFF)
option(SUPPRESS_COMPILER_WARNINGS  "Suppress default compiler warnings of Astaroth" OFF)
option(USE_DISTRIBUTED_IO          "Use distributed IO (one file per process) instead of collective" ON)
option(USE_HIP                     "Use HIP as the underlying GPGPU library instead of CUDA" OFF)
option(USE_PERFSTUBS               "Build with perfstubs" OFF)
option(USE_POSIX_IO                "Uses POSIX I/O less error prone, but increased overheads." ON)
option(USE_VENDORED_PERFSTUBS      "Use the vendored perfstubs in 3rd_party/perfstubs" ON)
option(VERBOSE                     "Enables various status and warning messages" OFF)

## Project-wide compilation flags
# To allow compiling device HIP code across multiple translation units (TUs) we
# need to use all of the following flags.
# -fgpu-rdc is the main flag that enables compiling GPU code as relocatable
# device code.
# --offload-new-driver controls what offload driver inside of LLVM is used.
# Through testing I found that only this new one (available at least since
# LLVM 15) is capable of properly linking device symbols. HIP officially
# switched to this offload driver in LLVM 23 and has been dropped since.
# Therefore we need to keep this option at least until that release. Here are
# LLVM versions in important ROCm releases:
# 10.0.0 -> 24.0.0
# 7.14.0 -> 23.0.0
# 7.2.0  -> 22.0.0
# 7.0.0  -> 20.0.0
# 6.0.0  -> 17.0.0
# 5.3.0  -> 15.0.0
# In other words, we need the flag for ROCm <7.14 and need to stop using it
# since version 10.0.0. The condition is handled after finding the HIP
# dependency using find_package().
macro(target_needs_separable_compilation target)
    target_compile_options(${target} PUBLIC $<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>)
    set_target_properties(
        ${target}
        PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
    )
endmacro()

macro(target_needs_device_side_linking target)
    target_link_options(${target} PRIVATE $<$<LINK_LANGUAGE:HIP>:-fgpu-rdc>)
    set_target_properties(
        ${target}
        PROPERTIES
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endmacro()

# -Werror TODO read
if(NOT SUPPRESS_COMPILER_WARNINGS)
    set(COMMON_FLAGS "-DOMPI_SKIP_MPICXX -Wfatal-errors -Wall -Wextra -Wdouble-promotion -Wfloat-conversion -Wshadow -Wno-unused-result -Wno-cast-function-type") #-DOMPI_SKIP_MPICXX is to force OpenMPI to use the C interface
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COMMON_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COMMON_FLAGS}")
endif()

set(MINIMUM_HIP_VERSION "5.3")

set(AC_BASE_PATH "${CMAKE_SOURCE_DIR}")
add_definitions(-DAC_BASE_PATH="${AC_BASE_PATH}")

set(AC_BINARY_PATH "${CMAKE_BINARY_DIR}")
add_definitions(-DAC_BINARY_PATH="${AC_BINARY_PATH}")
add_definitions(-DRUNTIME_CMAKE_FLAGS="{$RUNTIME_CMAKE_FLAGS}")

if (RUNTIME_COMPILATION)
    add_definitions(-DAC_RUNTIME_COMPILATION=1)
else()
    add_definitions(-DAC_RUNTIME_COMPILATION=0)
endif()

if (LAGRANGIAN_GRID)
    add_definitions(-DAC_LAGRANGIAN_GRID=1)
else()
    add_definitions(-DAC_LAGRANGIAN_GRID=0)
endif()
if(PROFILING_ENABLED)
    add_definitions(-DPROFILING_ENABLED=1)
else()
    add_definitions(-DPROFILING_ENABLED=0)
endif()


#TP: If CPU_BUILD is explicitly asked for it takes presedence over env variable.
#    The command line argument should anyways always takes presedence but the CMake code
#    for it seems unnecessary ugly/verbose so implemented the more important case for now
if (NOT CPU_BUILD AND DEFINED ENV{AC_CPU_BUILD})
    set(CPU_BUILD $ENV{AC_CPU_BUILD})
    message("Set CPU_BUILD=${CPU_BUILD} from ENV value")
endif()

if (SUPPORT_MAJOR_ARCHITECTURES AND DEFINED ENV{AC_SUPPORT_MAJOR_ARCHITECTURES})
    set(SUPPORT_MAJOR_ARCHITECTURES $ENV{AC_SUPPORT_MAJOR_ARCHITECTURES})
    message("Set SUPPORT_MAJOR_ARCHITECTURES=${SUPPORT_MAJOR_ARCHITECTURES} from ENV value")
endif()

if(NOT SUPPRESS_COMPILER_WARNINGS)
add_compile_options(# C/CXX/CUDA/HIP
                    # $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Werror>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wfatal-errors>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wall>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wextra>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wdouble-promotion>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wfloat-conversion>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-parentheses-equality>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wshadow>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-unused-result>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-unused-parameter>
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-unused-function>
                    # Workaround: MPI_CXX_SKIP_MPICXX not applied properly for some reason
                    $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-DOMPI_SKIP_MPICXX>
)
endif()

set(USE_CUDA OFF)
## CUDA and HIP
find_package(CUDAToolkit QUIET)
find_package(HIP QUIET)
if (NOT USE_HIP AND NOT CPU_BUILD AND CUDAToolkit_FOUND)
    set(USE_CUDA ON)
    message(STATUS "CUDA found")
    enable_language(CUDA)
    add_compile_options(-DDEVICE_ENABLED)
    add_compile_options(-DCUDA_ENABLED)
    include_directories(SYSTEM ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}) # Silence warnings originating from CUDA headers
    ##TP: do not set GPU architectures to speedup debug compilations
    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    else()
        if(DEFINED GPU_ARCH)
            set(CMAKE_CUDA_ARCHITECTURES "${GPU_ARCH}")
        elseif(SUPPORT_MAJOR_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES "all-major")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "native")
        endif()
    endif()

    message(STATUS "Enabled CUDA architectures (Astaroth): " ${CMAKE_CUDA_ARCHITECTURES})
elseif (NOT CPU_BUILD AND (USE_HIP OR HIP_FOUND))
    if (${HIP_VERSION} VERSION_LESS "${MINIMUM_HIP_VERSION}")
        message(ERROR "Minimum required version of HIP is ${MINIMUM_HIP_VERSION}.")
    endif()

    set(USE_HIP ON)
    message(STATUS "HIP found")
    enable_language(HIP)

    if (${HIP_VERSION} VERSION_LESS "10.0.0" AND
        NOT (${HIP_VERSION} VERSION_GREATER "6.2.99" AND ${HIP_VERSION} VERSION_LESS "6.4")
    )
        add_compile_options($<$<COMPILE_LANGUAGE:HIP>:--offload-new-driver>)
        set(AC_HIP_OFFLOAD_NEW_DRIVER ON)
    endif()

    add_compile_options(
        -DDEVICE_ENABLED
        -DHIP_ENABLED
    )
    include_directories(SYSTEM ${HIP_INCLUDE_DIRS}) # Silence warnings originating from HIP headers

    ##TP: do not set GPU architectures to speedup debug compilations
    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    else()
	if(NOT DEFINED GPU_ARCH)
	  # Detect the GPUs of the build machine, fall back to gfx90a;gfx908 if none found (e.g. on a login node).
	  # GPU_ARCH is inherited by acc-runtime and acc-comm.
	  find_program(ROCM_AGENT_ENUMERATOR NAMES rocm_agent_enumerator amdgpu-arch
	               HINTS ${ROCM_PATH}/bin $ENV{ROCM_PATH}/bin /opt/rocm/bin)
	  if(ROCM_AGENT_ENUMERATOR)
	    execute_process(COMMAND ${ROCM_AGENT_ENUMERATOR} OUTPUT_VARIABLE DETECTED_GPU_ARCHS
	                    RESULT_VARIABLE DETECT_GPU_ARCHS_RESULT ERROR_QUIET)
	    if(DETECT_GPU_ARCHS_RESULT EQUAL 0)
	      string(REGEX MATCHALL "gfx[0-9a-f]+" DETECTED_GPU_ARCHS "${DETECTED_GPU_ARCHS}")
	      list(REMOVE_ITEM DETECTED_GPU_ARCHS gfx000) # gfx000 is the CPU agent
	      list(REMOVE_DUPLICATES DETECTED_GPU_ARCHS)
	    else()
	      set(DETECTED_GPU_ARCHS "")
	    endif()
	  endif()
	  if(DETECTED_GPU_ARCHS)
	    set(GPU_ARCH "${DETECTED_GPU_ARCHS}")
	    message(STATUS "Detected HIP architectures: ${GPU_ARCH}")
	  else()
	    set(GPU_ARCH "gfx90a;gfx908")
	    message(STATUS "Could not detect HIP architectures, using default: ${GPU_ARCH}")
	  endif()
	endif()
	set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}")
    endif()
    message(STATUS "Enabled HIP architectures (Astaroth): " ${CMAKE_HIP_ARCHITECTURES})
    set(HIP_BUILD ON)
else()
    set(CPU_BUILD ON)
    message(WARNING "Did not find CUDA or HIP; Reverting to CPU-only build")
endif()

if(CPU_BUILD)
    add_definitions(-DAC_CPU_BUILD=1)
else()
    add_definitions(-DAC_CPU_BUILD=0)
endif()

## Global flags
if (USE_HIP)
    add_definitions(-DAC_USE_HIP=1)
endif()

if (DOUBLE_PRECISION)
    add_definitions(-DAC_DOUBLE_PRECISION=1)
else()
    add_definitions(-DAC_DOUBLE_PRECISION=0)
endif()

if (VERBOSE)
    add_definitions(-DAC_VERBOSE=1)
endif ()

if (MPI_ENABLED)
    add_definitions(-DAC_MPI_ENABLED=1)
else()
    add_definitions(-DAC_MPI_ENABLED=0)
endif ()

function(ac_link_mpi target)
    if (MPI_ENABLED)
        set(MPI_CXX_SKIP_MPICXX ON) # Skip MPI C++ bindings
        find_package(MPI REQUIRED COMPONENTS C)
        target_link_libraries(${target} PUBLIC MPI::MPI_C)
        target_include_directories(${target} PUBLIC ${MPI_INCLUDE_PATH})
    endif()
endfunction()

if (FFT_ENABLED)
    add_definitions(-DAC_FFT_ENABLED=1)
else()
    add_definitions(-DAC_FFT_ENABLED=0)
endif()
if (USE_POSIX_IO)
    add_definitions(-DUSE_POSIX_IO=1)
endif()
if (MULTIGPU_ENABLED)
  add_definitions(-DAC_MULTIGPU_ENABLED=1)
endif()
if (SINGLEPASS_INTEGRATION)
    add_definitions(-DAC_SINGLEPASS_INTEGRATION)
endif()
if (USE_DISTRIBUTED_IO)
    add_definitions(-DUSE_DISTRIBUTED_IO=1)
endif()
if (USE_PERFSTUBS)
    add_definitions(-DUSE_PERFSTUBS=1)
    include(${PROJECT_SOURCE_DIR}/cmake/configure_perfstubs.cmake)
endif()
if (DEBUG_SYNC)
    add_definitions(-DDEBUG_SYNC)
endif()

if (2D)
    add_definitions(-DTWO_D=1)
else () 
    add_definitions(-DTWO_D=0)
endif ()

set(AC_DEFAULT_CONFIG "${CMAKE_SOURCE_DIR}/config/astaroth.conf")
add_definitions(-DAC_DEFAULT_CONFIG="${AC_DEFAULT_CONFIG}")

## Subdirectories

# 3rd party
if (INCLUDE_3RD_PARTIES)
    add_subdirectory(3rdparty/inih)
endif()

# Astaroth modules
add_subdirectory(src/core/helpers)
add_subdirectory(src/core/decomposition)
add_subdirectory(src/core/update_params)
add_subdirectory(src/core/cuda_wrappers)
add_subdirectory(src/core/kernels)
add_subdirectory(src/core)
add_subdirectory(acc-runtime)

if (BUILD_TESTS)
    message(WARNING
"When using the BUILD_TESTS option make sure to set the DSL_MODULE_DIR and \
DSL_MODULE_FILE options accordingly and to only build a target that matches \
those options. Compiling all targets is expected to fail due to the way DSL is \
handled by the build system.
")

    add_subdirectory(test)
endif()

if (BUILD_UTILS)
    add_subdirectory(src/utils)
endif()

add_subdirectory(runtime_compilation)
## Have this as a separate option when no other "samples" are needed.

## Useful e.g. when compilation time is long e.g. with shock viscosity. 
if (BUILD_STANDALONE AND NOT BUILD_TESTS)
    add_subdirectory(samples/standalone_mpi)
endif()

if (BUILD_ADVECTION_EXAMPLE)
    add_subdirectory(samples/advection-example)
endif()

if (MPI_ENABLED AND BUILD_ACM)
    if (CPU_BUILD)
      set(HOST_ONLY_MODE ON)
    endif()
    add_subdirectory(acc-comm)
endif()

if (BUILD_SAMPLES)
    add_subdirectory(samples)
endif()

# User-specified program modules
if (PROGRAM_MODULE_DIR)
    get_filename_component(resolved_program_dir "${PROGRAM_MODULE_DIR}" ABSOLUTE
                           BASE_DIR ${CMAKE_SOURCE_DIR})
    add_subdirectory(${resolved_program_dir})
    message("Resolved program module dir: " ${resolved_program_dir})
endif()

if(EXTRA_SOURCES_DIR)
    add_subdirectory(${EXTRA_SOURCES_DIR} ${EXTRA_SOURCES_DIR}/cmake)
endif()


#Installation
install(
    DIRECTORY include/
    DESTINATION astaroth/include
)
install(
    DIRECTORY acc-runtime/api/
    DESTINATION astaroth/acc-runtime/api/
    FILES_MATCHING PATTERN "*.h"
)

install(
    EXPORT AstarothTargets
    FILE AstarothTargets.cmake
    NAMESPACE Astaroth::
    DESTINATION lib/cmake/Astaroth
)
include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/AstarothConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/AstarothConfig.cmake"
    INSTALL_DESTINATION lib/cmake/Astaroth
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/AstarothConfig.cmake"
    DESTINATION lib/cmake/Astaroth
)

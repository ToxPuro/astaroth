## Astaroth Core
add_library(astaroth_core_obj OBJECT)
set_target_properties(
    astaroth_core_obj
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)
target_include_directories(
    astaroth_core_obj
    PRIVATE
    ${AC_BASE_PATH}/include
    ${AC_BASE_PATH}/src
    ${AC_BASE_PATH}/src/core/kernels
)
target_link_libraries(
    astaroth_core_obj
    PRIVATE
    acc-runtime-headers
)
ac_link_mpi(astaroth_core_obj)

#TP: It is not that important that these are as efficient as possible
#    so can speed up compilation by setting their optimization level to 0
#    especially compute_steps.cc can slow the compilation (with RUNTIME_COMPILATION on LUMI)
#    (TODO: check that it is actually safe for performance to compile compute_steps.cc with -O0, but in all likelihood it is fine)
set_source_files_properties(
    compute_steps.cc
    debug.cc
    update_params.cc
    PROPERTIES COMPILE_FLAGS "-O0"
)
set_source_files_properties(
    stencil_accesses.cpp
    PROPERTIES COMPILE_DEFINITIONS AC_CPU_BUILD=1
)

target_sources(
    astaroth_core_obj
    PRIVATE
    ac_push.cc
    core.cc
    core.c
)

if(NOT RUNTIME_COMPILATION)
    target_sources(
        astaroth_core_obj
        PRIVATE
        analysis_helpers.cc
        astaroth.cc
        compute_steps.cc
        debug.cc
        device.cc
        grid.cc
        legacy.cc
        node.cc
        stencil_accesses.cpp
        task.cc
    )

    # JP: disabled due to being error-prone, verbose, and not using modern CMake practices
    # JP: Should consider enabling something here, e.g., CRAYPE GTL if still needed
    # JP: on LUMI (the workaround was done 1.5 years ago and there have been several LUMI
    # JP: updates since)
    # if (USE_HIP)
    #     find_package(hip)
    #     target_link_libraries(astaroth_core
    # 	PUBLIC
    #         kernels
    #         hip::host
    #     )

    #     if(DEFINED ENV{CRAYPE_VERSION})
    #         # Workaround due to hip/cmake/cray PE issue with GPU RDMA
    #         # If we're on a Cray machine, link against the GTL library
    #         # WARNING: this path may break, works on LUMI in June of 2023
    #         target_link_directories(astaroth_core
    #             PUBLIC
    # 	    /opt/cray/pe/lib64
    # 	#/opt/rocm-5.2.3/llvm/lib
    #         )
    #         target_link_libraries(astaroth_core
    #             PUBLIC
    #             mpi_gtl_hsa
    #         )
    #     endif()

    # JP: disabled as this caused issues on Triton. CMake should resolve these automatically.
    #    message("AMD GPU targets: ${AMDGPU_TARGETS}\n")
    #    foreach(amdgpu_target ${AMDGPU_TARGETS})
    #	target_link_libraries(astaroth_core
    #	    INTERFACE
    #	      --cuda-gpu-arch=${amdgpu_target}
    #	)
    #    endforeach()

    # else()
    #     find_package(CUDAToolkit)
    #     target_link_libraries(astaroth_core
    # 	PUBLIC
    # 	kernels CUDA::cudart CUDA::cuda_driver)
    # endif()

    # if (USE_PERFSTUBS)
    #     find_package(Threads)
    #     target_link_libraries(astaroth_core
    # 	PUBLIC
    #         perfstubs
    # 	Threads::Threads
    #     )
    # else()
    #     find_package(Threads REQUIRED)
    #     target_link_libraries(astaroth_core PRIVATE Threads::Threads)
    # endif()

    ## Options
    # if (MPI_ENABLED)
    #     target_link_libraries(astaroth_core
    # 	PUBLIC
    # 	MPI::MPI_C
    #     )
    # endif()
endif()

if(RUNTIME_COMPILATION)
    add_library(astaroth_core
        $<TARGET_OBJECTS:acc_runtime_compiler>
        $<TARGET_OBJECTS:ac_decomposition>
        $<TARGET_OBJECTS:ac_update_params>
        $<TARGET_OBJECTS:ac_cuda_wrappers>
        $<TARGET_OBJECTS:astaroth_helpers>
        $<TARGET_OBJECTS:astaroth_core_obj>
        $<TARGET_OBJECTS:astaroth_kernels>
    )
else()
    add_library(astaroth_core
        $<TARGET_OBJECTS:acc_runtime_compiler>
        $<TARGET_OBJECTS:ac_decomposition>
        $<TARGET_OBJECTS:ac_update_params>
        $<TARGET_OBJECTS:ac_cuda_wrappers>
        $<TARGET_OBJECTS:astaroth_helpers>
        $<TARGET_OBJECTS:astaroth_core_obj>
        $<TARGET_OBJECTS:astaroth_kernels>
        $<TARGET_OBJECTS:acc-runtime-driver>
    )

    check_linker_flag(C "LINKER:-Bsymbolic" C_HAVE_B_SYMBOLIC)
    check_linker_flag(CXX "LINKER:-Bsymbolic" CXX_HAVE_B_SYMBOLIC)
    if (C_HAVE_B_SYMBOLIC AND CXX_HAVE_B_SYMBOLIC)
        target_link_options(astaroth_core PRIVATE "LINKER:-Bsymbolic")
    endif()
endif()

set_target_properties(
    astaroth_core
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)
target_needs_device_side_linking(astaroth_core)
# A static archive is never linked itself, so the HIP device-side link of the
# relocatable device code (-fgpu-rdc) has to happen when the final executable
# is linked. Without it the old offload driver (e.g. ROCm 6.3 on LUMI) leaves
# __hip_fatbin_<hash> / __hip_gpubin_handle_<hash> undefined.
if (USE_HIP AND NOT CPU_BUILD AND NOT BUILD_SHARED_LIBS)
    set(AC_HIP_OFFLOAD_ARCH_FLAGS ${CMAKE_HIP_ARCHITECTURES})
    list(TRANSFORM AC_HIP_OFFLOAD_ARCH_FLAGS PREPEND "--offload-arch=")
    # The device link has to use the same offload driver as the compilation
    if (AC_HIP_OFFLOAD_NEW_DRIVER)
        list(APPEND AC_HIP_OFFLOAD_ARCH_FLAGS --offload-new-driver)
    endif()
    target_link_options(astaroth_core INTERFACE -fgpu-rdc --hip-link ${AC_HIP_OFFLOAD_ARCH_FLAGS})
endif()
target_link_libraries(
    astaroth_core
    PUBLIC
        acc-runtime-headers
        dl
)
if(NOT RUNTIME_COMPILATION)
    target_link_libraries(
        astaroth_core
        PUBLIC
        $<BUILD_LOCAL_INTERFACE:astaroth_kernels>
    )
endif()
ac_link_mpi(astaroth_core)
target_include_directories(astaroth_core
    PUBLIC
        $<BUILD_INTERFACE:${AC_BASE_PATH}/include>
        $<BUILD_INTERFACE:${AC_BASE_PATH}/src>
        $<BUILD_INTERFACE:${AC_BASE_PATH}/src/core/kernels>

        $<INSTALL_INTERFACE:astaroth/include>
        $<INSTALL_INTERFACE:astaroth/acc-runtime/api>
)

if (USE_HIP)
    # May need to link to hip::host at some point
     if(DEFINED ENV{CRAYPE_VERSION})
         # Workaround due to hip/cmake/cray PE issue with GPU RDMA
         # If we're on a Cray machine, link against the GTL library
         # The GTL library has to match the loaded cray-mpich: /opt/cray/pe/lib64 only has the system default version,
         # which can differ from the cray-mpich of the loaded software stack (e.g. an older LUMI stack)
         if(DEFINED ENV{CRAY_MPICH_ROOTDIR} AND EXISTS "$ENV{CRAY_MPICH_ROOTDIR}/gtl/lib")
             set(AC_CRAY_GTL_DIR "$ENV{CRAY_MPICH_ROOTDIR}/gtl/lib")
         else()
             # WARNING: this path may break, works on LUMI in June of 2023
             set(AC_CRAY_GTL_DIR /opt/cray/pe/lib64)
         endif()
         message(STATUS "Linking the Cray GTL library from ${AC_CRAY_GTL_DIR}")
         target_link_directories(astaroth_core
             PUBLIC
             ${AC_CRAY_GTL_DIR}
         )
         target_link_libraries(astaroth_core
             PUBLIC
             mpi_gtl_hsa
         )
     endif()
     target_link_libraries(astaroth_core
	     PUBLIC
		hip::host
	)
else()
    if (USE_CUDA)
    	target_link_libraries(astaroth_core PUBLIC CUDA::cudart_static)
    endif()
endif()
target_include_directories(astaroth_core
  	PUBLIC 
        $<BUILD_INTERFACE:${AC_BASE_PATH}/3rdparty/eigen>
)

install(TARGETS
    astaroth_core
    EXPORT AstarothTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

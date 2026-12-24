find_package(OpenCL REQUIRED)

message(STATUS "OpenCL Legacy found, Libraries: ${OpenCL_LIBRARIES}")
message(STATUS "OpenCL Legacy found, Includes: ${OpenCL_INCLUDE_DIRS}")

ggml_add_backend_library(ggml-opencl-legacy
                         ggml-opencl-legacy.cpp
                        )

target_compile_definitions(ggml-opencl-legacy PRIVATE CL_TARGET_OPENCL_VERSION=120)
target_link_libraries     (ggml-opencl-legacy PRIVATE OpenCL::OpenCL)
target_include_directories(ggml-opencl-legacy SYSTEM PRIVATE ${OpenCL_INCLUDE_DIRS})

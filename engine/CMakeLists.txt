cmake_minimum_required(VERSION 3.24)
project(njn_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target RTX 4090 (Ada Lovelace sm_89)
set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG -Wall -Wextra")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --use_fast_math -lineinfo -Xptxas -v -maxrregcount=128")

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(njn-engine
    src/main.cpp
)

set_source_files_properties(src/main.cpp PROPERTIES LANGUAGE CUDA)
target_link_libraries(njn-engine PRIVATE CUDA::cudart CUDA::cuda_driver pthread)

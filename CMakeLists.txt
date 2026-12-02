cmake_minimum_required(VERSION 3.18)
project(tango-ucx-pipeline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(tango-ucx CONFIG REQUIRED)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

add_library(device STATIC device/device.cpp)
target_include_directories(device PUBLIC .)
target_link_libraries(device PUBLIC tango-ucx::ucx)

pybind11_add_module(_device device/python.cpp)
target_link_libraries(_device PRIVATE device)
# The device package finds it in the build of the active environment.
set_target_properties(_device PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python)

add_executable(stage blocks/transforms/stage.cpp)
target_link_libraries(stage PRIVATE device)

# With the CUDA build of tango-ucx, its GPU runtime: an object file that registers itself, so it goes
# into each program directly. A static library would let the linker drop it.
if(TARGET tango-ucx::cuda)
    target_link_libraries(_device PRIVATE tango-ucx::cuda)
    target_link_libraries(stage PRIVATE tango-ucx::cuda)
endif()

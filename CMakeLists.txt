cmake_minimum_required(VERSION 3.20)

project(CFrost LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# without this the build is unoptimized (-O0) and very slow
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(CFrost
    Tensor/tensor.cpp
    Layers/Dense.cpp
    MathModules/CPU/custommath.cpp
    Activations/ActivationClasses.cpp
    LossClasses/LossClasses.cpp
    Models/sequential.cpp
    Optimizers/SGD.cpp
    Optimizers/AdamW.cpp
    Tokenizers/simple_tokenizer.cpp
)
target_include_directories(CFrost
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)
add_executable(CFrostLRTest tests/testLR.cpp)
target_link_libraries(CFrostLRTest PRIVATE CFrost)

add_executable(CFrostGradCheck tests/gradCheck.cpp)
target_link_libraries(CFrostGradCheck PRIVATE CFrost)

add_executable(CFrostTokenizerTest tests/test_tokenizer.cpp)
target_link_libraries(CFrostTokenizerTest PRIVATE CFrost)

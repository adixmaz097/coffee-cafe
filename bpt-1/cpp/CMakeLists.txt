cmake_minimum_required(VERSION 3.16)
project(bpt1 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-O3 -march=native -mpopcnt -Wall -Wextra)

include_directories(include)

add_executable(bpt1_demo
  src/main.cpp
  src/tokenizer.cpp
  src/bitlinear.cpp
  src/transformer.cpp
  src/cot.cpp
  src/training.cpp
)

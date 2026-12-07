cmake_minimum_required(VERSION 3.16)
project(CharChatNN LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -pedantic)
endif()

add_executable(charchatnn src/main.cpp)
target_include_directories(charchatnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

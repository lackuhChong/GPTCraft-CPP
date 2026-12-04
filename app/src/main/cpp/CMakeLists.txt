cmake_minimum_required(VERSION 3.22.1)
project(gptcraft LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_library(android-lib android REQUIRED)
find_library(log-lib log REQUIRED)
find_library(vulkan-lib vulkan REQUIRED)

add_library(android_native_app_glue STATIC
    ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c)
target_include_directories(android_native_app_glue PUBLIC
    ${ANDROID_NDK}/sources/android/native_app_glue)

add_library(gptcraft SHARED main.cpp)
target_include_directories(gptcraft PRIVATE ${ANDROID_NDK}/sources/android/native_app_glue)
target_compile_definitions(gptcraft PRIVATE VK_USE_PLATFORM_ANDROID_KHR)
target_link_libraries(gptcraft PRIVATE ${vulkan-lib} ${android-lib} ${log-lib} android_native_app_glue)
target_compile_options(gptcraft PRIVATE -Wall -Wextra -Wpedantic -Werror=return-type)

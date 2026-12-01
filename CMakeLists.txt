# cmake_minimum_required 必须写在最开头
cmake_minimum_required(VERSION 3.10)
project(ArmorDetector)

# C++17 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 当前源码目录加入头文件搜索路径
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# OpenCV 本地路径（沿用你原有配置）
set(OpenCV_DIR "E:/opencv4.5.2/opencv/build/x64/vc15/lib")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Eigen 本地路径 E:/eigen-3.4.0
set(EIGEN_ROOT "E:/eigen-3.4.0")
include_directories(${EIGEN_ROOT})

# --------主程序 detector（视频演示）--------
add_executable(detector
    main.cpp
    armor_detector.cpp
)
target_link_libraries(detector ${OpenCV_LIBS})

# --------独立仿真测试程序 filter_test--------
add_executable(filter_test
    filter_test.cpp
)
target_link_libraries(filter_test ${OpenCV_LIBS})

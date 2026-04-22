#! /bin/bash

###############################################################################
# ./clean_build.sh

mkdir -p build
# cmake -DCMAKE_BUILD_TYPE=Release -S ./ -B build/
# cmake -DCMAKE_BUILD_TYPE=Release -DIACLIB_WITH_CUDA=ON -S ./lib -B ./build
cmake -DCMAKE_BUILD_TYPE=Release -DIACLIB_WITH_GTEST=OFF -DIACLIB_WITH_CUDA=ON -DIACLIB_WITH_SIMPLE_TESTS=OFF -S ./lib -B ./build 

cmake --build ./build/
#! /bin/bash

if ./build_lib_with_CUDA.sh ; then
    echo "Build succeed. Launching cuda tests..."
    ./launch_cuTest.sh
else 
    echo "Build failed. Can't launch cuda tests."
fi
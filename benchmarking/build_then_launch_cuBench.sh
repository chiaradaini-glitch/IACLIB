#! /bin/bash
cd ..
if ./build_lib_with_CUDA.sh ; then
    echo "Build succeed. Launching cuda benchmarks..."
    cd benchmark
    ./launch_cuBench.sh
else 
    echo "Build failed. Can't launch cuda benchmarks."
    cd benchmark
fi

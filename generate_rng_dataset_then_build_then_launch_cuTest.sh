#! /bin/bash


# python lib/tools/generate_ref_and_test_dataset.py
# sleep 0.5s
./generate_rng_dataset.sh

if ./build_lib_with_CUDA.sh ; then
    echo "Build succeed. Launching cuda benchmarks..."
    ./launch_cuTest.sh
else 
    echo "Build failed. Can't launch cuda benchmarks."
fi
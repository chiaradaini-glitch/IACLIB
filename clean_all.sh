#! /bin/bash
echo clean all
cmake --build ./build/ --target clean
# TODO fix this. A bit overkill to rm here but tartget clean doesn't clean all ATM.
rm -R build 

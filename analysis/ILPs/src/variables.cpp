#include "../inc/variables.hpp"

BoolVarMatrix createAVars(IloEnv env, const std::vector<Node>& node_list, int numCores) {
    BoolVarMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloBoolVarArray(env, node_list.size());
        for (int i = 0; i < node_list.size(); ++i) {
            std::stringstream varNameStream;
            varNameStream << "a_" << p << "_" << i;
            vars[p][i] = IloBoolVar(env, varNameStream.str().c_str()); 
        }
    }
    return vars;
}

BoolVarMatrix createUVars(IloEnv env, int numCores, int pixels) {
    BoolVarMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloBoolVarArray(env, pixels);
        for (int i = 0; i < pixels; ++i) {
            std::stringstream varNameStream;
            varNameStream << "u_" << p << "_" << i;
            vars[p][i] = IloBoolVar(env, varNameStream.str().c_str());
        }
    }
    return vars;
}

BoolVarMatrix createUVars_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches) {
    BoolVarMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloBoolVarArray(env, batches.size());
        for (int i = 0; i < batches.size(); ++i) {
            std::stringstream varNameStream;
            varNameStream << "u_batch_" << p << "_" << i;
            vars[p][i] = IloBoolVar(env, varNameStream.str().c_str());
        }
    }
    return vars;
}

BoolVar3DMatrix createUVars3D(IloEnv env, int numCores, int pixels) {
    BoolVar3DMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloArray<IloBoolVarArray>(env, numCores);
        for (int q = 0; q < numCores; ++q) {
            vars[p][q] = IloBoolVarArray(env, pixels);
            for (int i = 0; i < pixels; ++i) {
                std::stringstream varNameStream;
                varNameStream << "u_" << p << "_" << q << "_" << i;
                vars[p][q][i] = IloBoolVar(env, varNameStream.str().c_str());
            }
        }
    }
    return vars;
}

BoolVar3DMatrix createUVars3D_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches) {
    BoolVar3DMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloArray<IloBoolVarArray>(env, numCores);
        for (int q = 0; q < numCores; ++q) {
            vars[p][q] = IloBoolVarArray(env, batches.size());  // Iterate over the number of batches
            for (int i = 0; i < batches.size(); ++i) {
                std::stringstream varNameStream;
                varNameStream << "u_" << p << "_" << q << "_batch" << i;  // Include batch index
                vars[p][q][i] = IloBoolVar(env, varNameStream.str().c_str());  // Assign variable for each batch
            }
        }
    }
    return vars;
}

BoolVarMatrix createCVars(IloEnv env, int numCores, int pixels, PlatformParameters& params) {
    BoolVarMatrix vars(env, numCores);
    int coalesced_blocks = (pixels + params.coalesed_block - 1) / params.coalesed_block;
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloBoolVarArray(env, coalesced_blocks);
        for (int i = 0; i < coalesced_blocks; ++i) {
            std::stringstream varNameStream;
            varNameStream << "c_" << p << "_" << i;
            vars[p][i] = IloBoolVar(env, varNameStream.str().c_str());
        }
    }
    return vars;
}

BoolVarMatrix createCVars_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches, PlatformParameters& params) {
    BoolVarMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        int totalCoalescedBlocks = 0;
        for (const auto& batch : batches) {
            int batchPixels = batch.pixels.size();
            int coalesced_blocks = (batchPixels + params.coalesed_block - 1) / params.coalesed_block;
            totalCoalescedBlocks += coalesced_blocks;
        }
        vars[p] = IloBoolVarArray(env, totalCoalescedBlocks);
        for (int i = 0; i < totalCoalescedBlocks; ++i) {
            std::stringstream varNameStream;
            varNameStream << "c_" << p << "_" << i;
            vars[p][i] = IloBoolVar(env, varNameStream.str().c_str());
        }
    }
    return vars;
}

BoolVar3DMatrix createCVars3D(IloEnv env, int numCores, int pixels, PlatformParameters& params) {
    BoolVar3DMatrix vars(env, numCores);
    int coalesced_blocks = (pixels + params.coalesed_block - 1) / params.coalesed_block;
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloArray<IloBoolVarArray>(env, numCores);
        for (int q = 0; q < numCores; ++q) {
            vars[p][q] = IloBoolVarArray(env, coalesced_blocks);
            for (int i = 0; i < coalesced_blocks; ++i) {
                std::stringstream varNameStream;
                varNameStream << "c_" << p << "_" << q << "_" << i;
                vars[p][q][i] = IloBoolVar(env, varNameStream.str().c_str());
            }
        }
    }
    return vars;
}

BoolVar3DMatrix createCVars3D_batch(IloEnv env, int numCores, const std::vector<ImageBatch>& batches, PlatformParameters& params) {
    BoolVar3DMatrix vars(env, numCores);
    for (int p = 0; p < numCores; ++p) {
        vars[p] = IloArray<IloBoolVarArray>(env, numCores);
        for (int q = 0; q < numCores; ++q) {
            int totalCoalescedBlocks = 0;
            for (const auto& batch : batches) {
                int batchPixels = batch.pixels.size();
                int coalesced_blocks = (batchPixels + params.coalesed_block - 1) / params.coalesed_block;
                totalCoalescedBlocks += coalesced_blocks;
            }
            vars[p][q] = IloBoolVarArray(env, totalCoalescedBlocks);
            for (int i = 0; i < totalCoalescedBlocks; ++i) {
                std::stringstream varNameStream;
                varNameStream << "c_" << p << "_" << q << "_batch" << i;
                vars[p][q][i] = IloBoolVar(env, varNameStream.str().c_str());
            }
        }
    }
    return vars;
}

std::vector<std::vector<bool>> extractSolution(IloCplex& cplex, const BoolVarMatrix& vars, int numCores) {
    std::vector<std::vector<bool>> solution(numCores, std::vector<bool>(vars[0].getSize()));
    for (int p = 0; p < numCores; ++p) {
        for (int i = 0; i < vars[p].getSize(); ++i) {
            solution[p][i] = cplex.getValue(vars[p][i]) > 0.5; // Convert binary variables to boolean values
        }
    }
    return solution;
}

BoolMatrix convertToBoolMatrix(const BoolVarMatrix& cplexMatrix, IloCplex& cplex) {
    BoolMatrix matrix(cplexMatrix.getSize(), std::vector<bool>(cplexMatrix[0].getSize()));
    for (int i = 0; i < cplexMatrix.getSize(); ++i) {
        for (int j = 0; j < cplexMatrix[0].getSize(); ++j) {
            matrix[i][j] = cplex.getValue(cplexMatrix[i][j]);  // Extract value from CPLEX variable
        }
    }
    return matrix;
}

void printBoolMatrix(const BoolMatrix& matrix) {
    for (const auto& row : matrix) {
        for (bool val : row) {
            std::cout << val << " ";  // Print each boolean value
        }
        std::cout << std::endl;  // Newline after each row
    }
}

Bool3DMatrix convertToBoolMatrix3D(const BoolVar3DMatrix& cplexMatrix3D, IloCplex& cplex) {
    int dim1 = cplexMatrix3D.getSize();
    int dim2 = cplexMatrix3D[0].getSize();
    int dim3 = cplexMatrix3D[0][0].getSize();

    // Initialize 3D bool matrix
    Bool3DMatrix matrix(dim1, std::vector<std::vector<bool>>(dim2, std::vector<bool>(dim3)));

    // Populate the matrix with values from the CPLEX solution
    for (int i = 0; i < dim1; ++i) {
        for (int j = 0; j < dim2; ++j) {
            for (int k = 0; k < dim3; ++k) {
               try {
                    // Attempt to extract value from CPLEX variable
                    double value = cplex.getValue(cplexMatrix3D[i][j][k]);
                    matrix[i][j][k] = value > 0.5;  // Convert value to boolean
                    } catch (const IloException& e) {
                    // Handle case where value extraction fails
                    std::cerr << "Error 106: Error extracting value at index (" << i << ", " << j << ", " << k 
                              << "): " << e.getMessage() << std::endl;
                    matrix[i][j][k] = false;  // Default to false in case of error
                }
            }
        }
    }

    return matrix;
}

// std::vector<ImageBatch> generateImageBatches(int imageHeight, int imageWidth, int imageDepth, int kernelSize, int stride) {
//     if (stride > kernelSize) {
//         throw std::invalid_argument("Stride cannot be greater than kernel size.");
//     }

//     std::vector<ImageBatch> batches;

//     // Loop over each channel (depth = 1 for each batch)
//     for (int d = 0; d < imageDepth; ++d) {
//         for (int row_start = 0; row_start < imageHeight; row_start += stride) {
//             // Calculate row_end ensuring it does not exceed imageHeight
//             int row_end = std::min(row_start + kernelSize, imageHeight);

//             // Ensure the last batch is properly handled, even if it has fewer rows
//             if (row_end - row_start < kernelSize && row_end < imageHeight) {
//                 row_end = imageHeight;  // Adjust to include all remaining rows
//             }

//             std::unordered_set<int> rows;
//             int row_offset = d * imageHeight;

//             // Collect rows for the batch
//             for (int r = row_start; r < row_end; ++r) {
//                 rows.insert(r + row_offset);
//             }

//             ImageBatch batch(row_start, row_end, imageWidth, d);
//             batch.rows = rows;

//             // Add pixels to the batch
//             for (int r = row_start; r < row_end; ++r) {
//                 for (int c = 0; c < imageWidth; ++c) {
//                     int pixelIndex = (r * imageWidth + c) + d * imageHeight * imageWidth;
//                     batch.pixels.insert(pixelIndex);
//                 }
//             }

//             batches.push_back(batch);
//         }
//     }

//     return batches;
// }

// this function does just lines of pixels
std::vector<ImageBatch> generateImageBatches(int imageHeight, int imageWidth, int imageDepth, int kernelSize, int stride) {
    if (stride > kernelSize) {
        throw std::invalid_argument("Stride cannot be greater than kernel size.");
    }

    std::vector<ImageBatch> batches;
    int row_index = 0;
    // Loop over each channel (depth)
    for (int d = 0; d < imageDepth; ++d) {
        for (int row_start = 0; row_start < imageHeight; row_start += 1) {
            // Single row batch
            int row_end = row_start + 1; // Just one row

            ImageBatch batch(row_start, row_end, imageWidth, d);

            // Add pixels for the entire row
            for (int c = 0; c < imageWidth; ++c) {
                int pixelIndex = (row_start * imageWidth + c) + d * imageHeight * imageWidth;
                batch.pixels.insert(pixelIndex);
            }

            // Populate rows for this batch
            batch.rows.insert(row_index);
            row_index++;
            batches.push_back(batch);
        }
    }

    return batches;
}

std::vector<CoalescedBlock> createCoalescedBlocks(int totalPixels, int coalescedBlockSize) {
    int numBlocks = (totalPixels + coalescedBlockSize - 1) / coalescedBlockSize;  // Calculate number of blocks
    std::vector<CoalescedBlock> coalescedBlocks;  // Vector to hold the blocks

    // Fill each block with pixel indices
    for (int blockIdx = 0; blockIdx < numBlocks; ++blockIdx) {
        int startIdx = blockIdx * coalescedBlockSize;  // Starting index of the block
        int endIdx = std::min(startIdx + coalescedBlockSize, totalPixels);  // Ending index of the block

        // Create a coalesced block and fill it with pixel indices
        CoalescedBlock block(startIdx, endIdx);
        for (int i = startIdx; i < endIdx; ++i) {
            block.pixels.insert(i);
        }

        // Add the block to the coalescedBlocks vector
        coalescedBlocks.push_back(block);
    }

    return coalescedBlocks;  // Return the vector of coalesced blocks
}

void resizeBoolMatrix(BoolMatrix& matrix, int newCols, int depth) {
    int oldCols = matrix[0].size()/depth; // Get the number of columns in the first row

    if (oldCols < newCols) {
        int difference = newCols - oldCols; // How many columns to add

        // Iterate over each row (matrix[i])
        for (int i = 0; i < matrix.size(); i++) {
            for (int d = 0; d < depth; d++) {
                for (int j = 0; j < difference; j++) {
                    // We want to insert at the position where new columns should be added
                    int insertPosition = ((oldCols - 1)* d + j + 1);  // Where the new column will go

                    // Insert the new column at the calculated position, initialized to 'false'
                    matrix[i].insert(matrix[i].begin() + insertPosition, false); // Insert at specific position
                }
            }
        }
    }
}




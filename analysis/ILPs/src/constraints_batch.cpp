#include "../inc/constraints_batch.hpp"

IloConstraintArray createBatchAssignmentConstraints(IloEnv env, BoolVarMatrix a, BoolVarMatrix u, const nodeDataMap &node_map, int numCores, std::vector<ImageBatch> batches) {
    IloConstraintArray constraints(env);
    for (int b = 0; b < batches.size(); ++b) {  // Iterate over batches
        const auto &batch = batches[b];

        // Identify all nodes relevant to this batch
        std::unordered_set<int> relevantNodes;
        for (const auto &node : node_map) {
            int nodeIdx = node.first;
            for (int pixel : batch.pixels) {
                if (node.second.pixels.find(pixel) != node.second.pixels.end()) {
                    relevantNodes.insert(nodeIdx);
                    break;  // This node is relevant to this batch
                }
            }
        }

        for (int p = 0; p < numCores; ++p) {  // Iterate over cores
            // Create an expression to aggregate all relevant nodes for this batch and core
            IloExpr nodeAssigned(env);
            for (int nodeIdx : relevantNodes) {
                nodeAssigned += a[p][nodeIdx];
            }

            // Constraint: If any node is assigned to core `p` for this batch, `u[p][b]` is 1
            IloConstraint assignConstraint(u[p][b] <= nodeAssigned);
            assignConstraint.setName(("Assign_u_" + std::to_string(p) + "_batch_" + std::to_string(b)).c_str());
            constraints.add(assignConstraint);

            // Constraint: If `u[p][b]` is 1, at least one relevant node must be assigned to core `p`
            IloConstraint linkConstraint(nodeAssigned <= u[p][b] * a[0].getSize());
            linkConstraint.setName(("Link_u_" + std::to_string(p) + "_batch_" + std::to_string(b)).c_str());
            constraints.add(linkConstraint);

            nodeAssigned.end();
        }
    }

    return constraints;
}

IloConstraintArray createCoalescedBlockConstraintsBatch(
    IloEnv env, BoolVarMatrix a, BoolVarMatrix u, BoolVarMatrix c,
    const nodeDataMap &node_map, PlatformParameters& params, int numCores,
    std::vector<ImageBatch>& batches) 
{
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;  // Size of coalesced blocks
    int totalPixels = 0;

    // Compute total pixels across all batches
    for (const auto& batch : batches) {
        totalPixels += batch.pixels.size();
    }

    // Create coalesced blocks for all batches combined
    auto coalescedBlocks = createCoalescedBlocks(totalPixels, C);

    // Iterate over cores
    for (int p = 0; p < numCores; ++p) {
        int blockIdx = 0;  // Index for coalesced blocks

        // Iterate over the coalesced blocks
        for (const auto& block : coalescedBlocks) {
            IloExpr blockSelected(env);

            // Iterate over batches to check their relation to the current coalesced block
            for (int batchIdx = 0; batchIdx < batches.size(); ++batchIdx) {
                const auto& batch = batches[batchIdx];

                // Check if the batch contains any pixel from the coalesced block
                for (int pixelIdx : block.pixels) {
                    if (batch.pixels.find(pixelIdx) != batch.pixels.end()) {
                        // Accumulate all corresponding batch variables
                        blockSelected += u[p][batchIdx];
                        break;  // Only need one match to include the batch
                    }
                }
            }

            // Add the constraint: coalesced block is active if any associated batch is active
            std::string constraintName = 
                "Coalesced_BlockConstraintCore_" + std::to_string(p) +
                "_Block" + std::to_string(blockIdx);

            IloConstraint blockConstraint(c[p][blockIdx] == (blockSelected > 0));
            blockConstraint.setName(constraintName.c_str());
            constraints.add(blockConstraint);

            blockSelected.end();  // Clean up the expression

            // Increment block index
            blockIdx++;
        }
    }

    return constraints;
}

IloConstraintArray create3DCoalescedBlockConstraintsBatch(
    IloEnv env, BoolVarMatrix a, BoolVar3DMatrix u_3D, BoolVar3DMatrix c_3D,
    const nodeDataMap &node_map, PlatformParameters &params, int numCores,
    std::vector<ImageBatch> &batches) 
{
    IloConstraintArray constraints(env);
    int C = params.coalesed_block;  // Size of coalesced blocks
    int totalPixels = 0;

    // Compute total pixels across all batches
    for (const auto &batch : batches) {
        totalPixels += batch.pixels.size();
    }

    // Create coalesced blocks for all pixels combined
    auto coalescedBlocks = createCoalescedBlocks(totalPixels, C);

    // Iterate over cores
    for (int p = 0; p < numCores; ++p) {
        for (int q = 0; q < numCores; ++q) {
            int blockIdx = 0;  // Index for coalesced blocks

            // Iterate over the coalesced blocks
            for (const auto &block : coalescedBlocks) {
                IloExpr blockActive(env);

                // Iterate over batches to check their relation to the current coalesced block
                for (int batchIdx = 0; batchIdx < batches.size(); ++batchIdx) {
                    const auto &batch = batches[batchIdx];

                    // Check if the batch contains any pixel from the coalesced block
                    for (int pixelIdx : block.pixels) {
                        if (batch.pixels.find(pixelIdx) != batch.pixels.end()) {
                            // Accumulate the `u_3D` variables for matching batches
                            blockActive += u_3D[p][q][batchIdx];
                            break;  // Only need one match to include the batch
                        }
                    }
                }

                // Add the constraint: coalesced block is active if any associated batch is active
                std::string constraintName =
                    "3DCoalesced_BlockConstraintCore_" + std::to_string(p) +
                    "_" + std::to_string(q) + "_Block" + std::to_string(blockIdx);

                IloConstraint blockConstraint(c_3D[p][q][blockIdx] == (blockActive > 0));
                blockConstraint.setName(constraintName.c_str());
                constraints.add(blockConstraint);

                blockActive.end();  // Clean up the expression

                // Increment block index
                blockIdx++;
            }
        }
    }

    return constraints;
}


IloConstraintArray createCopyBetweenSPRAMConstraintsBatch(IloEnv env, BoolMatrix a_previous, BoolVarMatrix a, BoolVar3DMatrix u_3D, const nodeDataMap &node_map, int numCores, std::vector<ImageBatch> batches) {
    IloConstraintArray constraints(env);
    std::unordered_map<std::tuple<int, int, int>, bool, TupleHash> u_3DHasConstraint;

    if (a_previous.size() != u_3D.getSize()) {
        std::cerr << "Error: Mismatch in outer dimensions between a_previous and u_3D.\n";
        std::cerr << "a_previous size: " << a_previous.size() 
                << ", u_3D size: " << u_3D.getSize() << std::endl;
        throw std::runtime_error("Size mismatch in outer dimensions of a_previous and u_3D");
    }

    if (a_previous[0].size() != u_3D[0][0].getSize()) {
        std::cerr << "Error: Mismatch in inner dimensions between a_previous and u_3D.\n";
        std::cerr << "a_previous size: " << a_previous[0].size() 
                << ", u_3D size: " << u_3D[0][0].getSize() << std::endl;
        throw std::runtime_error("Size mismatch in inner dimensions of a_previous and u_3D");
    }
    // for (auto& batch : batches) {
    //     batch.print();
    // }

    for (int b = 0; b < batches.size(); ++b) {  // Iterate over batches
        const auto &batch = batches[b];
        // std::cerr << "Processing batch " << b << ": rows=" << batch.rows.size()
        //         << ", pixels=" << batch.pixels.size() << std::endl;
        // for (int row : batch.rows) {
        //     std::cerr << "  Row: " << row << std::endl;
        // }

        // Identify all nodes relevant to this batch
        std::unordered_set<int> relevantNodes;
        for (const auto &node : node_map) {
            int nodeIdx = node.first;
            for (int pixel : batch.pixels) {
                if (node.second.pixels.find(pixel) != node.second.pixels.end()) {
                    relevantNodes.insert(nodeIdx);
                    break;  // This node is relevant to this batch
                }
            }
        }

        if (relevantNodes.empty()) {
            std::cerr << "Warning: Batch " << b << " has no relevant nodes.\n";
            batches[b].print();
            continue;  // Skip this batch
        }

        for (int q = 0; q < numCores; ++q) {  // Iterate over destination cores
            IloExpr batchAssigned(env);

            // Aggregate assignments for all relevant nodes on core `q`
            for (int nodeIdx : relevantNodes) {
                if (q >= a.getSize() || nodeIdx >= a[q].getSize()) {
                    std::cerr << "Error 103: Out of bounds access in 'a': q=" << q << ", nodeIdx=" << nodeIdx << std::endl;
                    continue;
                }
                batchAssigned += a[q][nodeIdx];
            }

            // Binary variable for batch assignment
            IloBoolVar batchAssignedBinary(env);
            constraints.add(batchAssignedBinary == (batchAssigned >= 1));

            for (int p = 0; p < numCores; ++p) {  // Iterate over source cores
                for (int row : batch.rows) {
                    // Validate indices for `u_3D` and `a_previous`
                    if (row >= u_3D[q][p].getSize()) {
                        std::cerr << "Error 104: Out of bounds access in 'u_3D': u_3D[q][p].getSize()=" 
                                  << u_3D[q][p].getSize() << ", row=" << row << std::endl;
                        continue;
                    }
                    if (row >= a_previous[p].size()) {
                        std::cerr << "Error 105: Out of bounds access in 'a_previous': a_previous[p].size()= " 
                                  << a_previous[p].size() << ", row=" << row << std::endl;
                        continue;
                    }

                    // Add constraints for u_3D based on batch assignment and previous state
                    constraints.add(u_3D[q][p][row] <= batchAssignedBinary);
                    constraints.add(u_3D[q][p][row] <= a_previous[p][row]);
                    constraints.add(u_3D[q][p][row] >= batchAssignedBinary + a_previous[p][row] - 1);

                    // Mark this u_3D variable as constrained
                    u_3DHasConstraint[{q, p, row}] = true;
                }
            }

            batchAssigned.end();  // Clean up expression
        }
    }

    // Validate that all u_3D variables have constraints
    for (int q = 0; q < u_3D.getSize(); ++q) {
        for (int p = 0; p < u_3D[q].getSize(); ++p) {
            for (int row = 0; row < u_3D[q][p].getSize(); ++row) {
                if (!u_3DHasConstraint[{q, p, row}]) {
                    std::cerr << "Error 107: No constraint found for u_3D[" << q << "][" << p << "][" << row << "]"
                          << ". Check batch and node relevance.\n";
                }
            }
        }
    }

    return constraints;
}

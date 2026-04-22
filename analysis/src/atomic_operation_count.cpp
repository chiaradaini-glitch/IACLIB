#include "atomic_operation_count.hpp"

int countOperations (CNN *cnn) {
    Layer *iterator = cnn->layers;
    int count = 0;

    while (NULL != iterator && iterator->type != FC) {
        count += iterator->data.shape.height * iterator->data.shape.width * iterator->data.shape.depth;
        iterator = iterator->top;
    }
    return count;
}

int countMaxExTime(CNN *cnn, DATA3D *image, PlatformParameters& params) {
    Layer *iterator = cnn->layers;
    int count = 0;
    DATA3D *input = image;
    DATA3D output;

    while (NULL != iterator && iterator->type != FC) {
        std::vector<Node> Nodes_list = createNodes(input, iterator, params);
        for (const Node& node : Nodes_list) {
            count += node.computation_cost + node.memory_cost*iterator->data.shape.depth*10;
        }

        initialize_DATA3D(
            &output,
            iterator->data.shape.width,
            iterator->data.shape.height,
            iterator->data.shape.depth
        );

        if (input != image) {
            free_DATA3D(input);  // Free previous input if not the original image
        }

        input = &output;
        iterator = iterator->top;
    }

    // Free memory for the final output if it is not the original input
    if (input != image) {
        free_DATA3D(input);
    }

    return count;
}

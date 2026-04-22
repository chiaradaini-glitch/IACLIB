#include <stdio.h>
#include <stdbool.h>

bool fc_raw(
    float *input,
    float *output,
    float *weights,
    float *biases,
    int input_size,
    int num_neurons
) {
    for (int neuron_idx = 0; neuron_idx < num_neurons; ++neuron_idx) {
        float sum = 0.0f;

        for (int input_idx = 0; input_idx < input_size; ++input_idx) {
            sum += input[input_idx] * weights[neuron_idx * input_size + input_idx];
        }

        sum += biases[neuron_idx];
        output[neuron_idx] = sum;
    }

    return true;
}

int main() {
    const int input_size = 4;
    const int num_neurons = 3;

    float input[input_size] = {1.0, 2.0, 3.0, 4.0};

    float weights[num_neurons * input_size] = {
        0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8,
        -0.1, -0.2, -0.3, -0.4
    };

    float biases[num_neurons] = {0.5, -0.5, 0.0};
    float output[num_neurons];

    fc_raw(input, output, weights, biases, input_size, num_neurons);

    return 0;
}

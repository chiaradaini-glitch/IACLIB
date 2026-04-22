#include "generated_code.h"

CNN *cnn;

void init_model() {
    int nb_classes = 2;  // or adjust if needed
    CNN cnn = read_model("model_path.json", IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH, nb_classes);
    read_weights(cnn, "weights_path.json");
}

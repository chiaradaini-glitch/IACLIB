
import json
from types import SimpleNamespace
import layers_tk
import csv

# TODO : more layer types + cleanup

#############################################################################
# 
# This outputs the number of "atomic" computations expected from a model description and input/image shape.
# The model comes from json model desciption file.
# 
#############################################################################

PATH = 'lib/model/TEST/' # when launch from IACLIB root path with >python lib/tools/generate_ref_and_test_dataset.py 
# Set/chose the model description file path
MODEL_DESCRIPTION_JSON_FILE_PATH = PATH + 'test_cnn_model_desc.json'
INPUTS_SHAPE_CSV_FILEPATH   = PATH + 'rng_ref_inputs_shape.csv'




#############################################################################
def logerr(errmsg):
    print("ERR| " + errmsg)




try:
    with open(MODEL_DESCRIPTION_JSON_FILE_PATH) as json_model_struct_file:
        # model_struct = json.load(json_model_struct_file)
        model_struct = json.load(json_model_struct_file, object_hook=lambda d: SimpleNamespace(**d))
except ValueError as e:
    logerr(e)

inputShape=[]
with open(INPUTS_SHAPE_CSV_FILEPATH, "r") as my_file:
    csv_reader = csv.reader(my_file)
    for line in csv_reader:
        if( line[0]== 'w_h_d'): # Minimal lazy check
            inputShape = [int(line[1]), int(line[2]), int(line[3])]
            print("Input/image shape (width, height, depth):")
            print("{")
            print("\twidth:" + str(inputShape[0]))
            print("\theight:" + str(inputShape[1]))
            print("\tdepth:" + str(inputShape[2]))
            print("}")
        else:
            logerr("No or bad input shape info. Check " + INPUTS_SHAPE_CSV_FILEPATH)
            exit(-1)
        break

# print(model_struct.network.layers)
# print(model_struct.network.layers[0].type)
# print(model_struct.network.layers[1].type)
print("")

for layer in model_struct.network.layers:
    # print(layer)
    lname = layer.name
    ltype = layer.type

    atype = None
    lparams = None
    results = None
    atype = layer.activation
    p = layer.param
    func = getattr(layers_tk, "get_" + ltype.lower() + "_stats")
    n_atomic_layer_func_ops = func(p)
    #TODO as above is necessary
    # n_atomic_activation_func_ops = 1

    # print("\t" + "x" + str(n_atomic_activation_func_ops))
    if (ltype == "Convolution"):
        kernel_size = p.kernel_size;
        num_output = p.num_output;
        stride = p.stride;
        padding = p.pad;


        # int oWidth	= (int)( ( inputs.shape.width  + padding*2 - (kWidth-1) ) / stride);
        # int oHeight	= (int)( ( inputs.shape.height + padding*2 - (kWidth-1) ) / stride);
        oWidth = int((inputShape[0] + padding*2 - (kernel_size-1)) / stride)
        oHeight = int((inputShape[1] + padding*2 - (kernel_size-1)) / stride)
        nAtomicConvolutions = oWidth*oHeight * inputShape[2] * num_output

        print(ltype + ": " + lname)
        print("{")
        print("\t" + "num_output: " + str(num_output))
        print("\t" + "kernel_size: " + str(kernel_size))
        print("\t" + "stride: " + str(stride))
        print("\t" + "padding: " + str(padding))
        print()
        print("\t" + "number of convolution functions: " + str(nAtomicConvolutions))
        if (atype!=None):
            print("\t" + "number of " + atype + " activation functions = nAtomicConvolutions: " + str(nAtomicConvolutions))
        print("}")
        # print("x" + str(n_atomic_layer_func_ops))


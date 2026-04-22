
#############################################################################
#############################################################################
#############################################################################
#############################################################################
import random
import argparse
import subprocess

#############################################################################
# Use this if you need a whole PyTorch reference dataset to 
# check/test IACLIB (or other) inference intermediates outputs/states
# (eg. between a convolution layer and a following pooling layer).
#
#
# Quick'n dirty script that take a model description file (in JSON format) and 
# input/image dimensions to generate:
#   - 1 input/image shape dims saved into its CSV file
#   - 1 random input/image (and intermediate layers' inputs) dataset sample saved into its CSV file
#   - 1 reference CNN model data (knls, biases, etc.) saved into its CSV file
#   - 1 reference outputs (and intermediate layers' outputs)  dataset into its CSV file
#
# sample command line:
# >python ../lib/tools/generate_ref_and_test_dataset.py -W 28 -H 28 -C 3 -f "jsonModelDescFilepath" -d "datasetFolder" > $benchmarkFolder/gen_dataset.log


#############################################################################
PATH = 'lib/model/TEST/' # when launch from IACLIB root path with >python lib/tools/generate_ref_and_test_dataset.py 
PATH = '../lib/model/TEST/' # when launch from IACLIB root path with >python lib/tools/generate_ref_and_test_dataset.py 
# Set/chose the model description file path
MODEL_DESCRIPTION_JSON_FILE_PATH = PATH + 'test_cnn_model_desc.json'
# Set/chose inputs/image dims

input_width = random.randint(7, 99)    # AKA 1st dim
input_height = random.randint(5, 99)   # AKA 2nd dim
input_channels = random.randint(1, 6)  # AKA 3rd dim

input_width = 26       # AKA 1st dim
input_height = 26      # AKA 2nd dim
input_channels = 3    # AKA 3rd dim

#############################################################################
# Generated files:
# !!! CAUTION !!! Any existing files will be overwrited.
# INPUTS_SHAPE_CSV_FILEPATH   = PATH + 'rng_ref_inputs_shape.csv'
# INPUTS_CSV_FILEPATH         = PATH + 'rng_ref_inputs.csv'
# WEIGHTS_CSV_FILEPATH        = PATH + 'rng_ref_weights.csv'
# OUTPUTS_CSV_FILEPATH        = PATH + 'rng_ref_outputs.csv'

# not used ATM
GENERATE_NEW_RNG_DATASET = 1



import json
from types import SimpleNamespace
import layers_tk
import torch.random
import torch.nn as nn

#############################################################################
# Generate a whole new random dataset including inputs data and kernels weights and such
# TODO proper usual CLI stuff with args
def generate_ref_and_test_dataset(jsonModelDescFilePath):
    print("Random generation of reference dataset with PyTorch for testing IACLIB.")

    try:
        with open(jsonModelDescFilePath) as json_model_struct_file:
            model_struct = json.load(json_model_struct_file, object_hook=lambda d: SimpleNamespace(**d))
    except ValueError as e:
        logerr(e)
    print("generate_ref_and_test_dataset for input shape: " + str(input_width)+"x"+ str(input_height)+"x"+ str(input_channels))
    inputShape = [input_width, input_height, input_channels]
    # open(INPUTS_SHAPE_CSV_FILEPATH, 'w').write( 'w_h_d,' + ','.join(map(str,inputShape))+"\n")

    # print(model_struct.network.layers)
    # print(model_struct.network.layers[0].type)
    # print(model_struct.network.layers[1].type)

    # int nb_classes = 2;
    if (GENERATE_NEW_RNG_DATASET==1):
        input = torch.randn(input_channels, input_height, input_width)
    else:
        print("Still in TODO... Exiting.")
        exit()


    # clear files
    with open(INPUTS_SHAPE_CSV_FILEPATH, "w") as file:
        file.write("")  
    with open(INPUTS_CSV_FILEPATH, "w") as file:
        file.write("")  
    with open(WEIGHTS_CSV_FILEPATH, "w") as file:
        file.write("")  
    with open(OUTPUTS_CSV_FILEPATH, "w") as file:
        file.write("")  
    # with open('rng_ref_model_params.csv'):
    if 1:
        for layer in model_struct.network.layers:
            print("------ layer " + layer.name + "---------------------------------------------")            
            # print(layer)
            ltype = layer.type
            atype = None
            lparams = None
            results = None
            atype = layer.activation
            p = layer.param
            func = getattr(layers_tk, "get_" + ltype.lower() + "_stats")
            n_atomic_layer_func_ops = func(p)
            #TODO as above is necessary
            n_atomic_activation_func_ops = 1



            print(ltype + " x " + str(n_atomic_layer_func_ops))
            print("\t" + atype + " x " + str(n_atomic_activation_func_ops))
            if (ltype=='Convolution'):
                # continue
                # print("raw params: " + str(p))
                print("\t" + "num_output: " + str(p.num_output))
                print("\t" + "kernel_size: " + str(p.kernel_size))
                print("\t" + "stride: " + str(p.stride))
                print("\t" + "padding: " + str(p.pad))

                # conv = nn.Conv2d(in_channels=input_channels, out_channels=(input_channels*p.num_output)

                conv = nn.Conv2d(in_channels=input_channels, out_channels=p.num_output
                                , kernel_size=p.kernel_size, stride=p.stride, padding=p.pad)
                # conv = nn.Conv2d(in_channels=input_channels, out_channels=p.num_output
                #                 , kernel_size=p.kernel_size, stride=p.stride, padding=p.pad, groups=input_channels)
                
                output = conv(input)
                if (atype == "RELU"):
                    input2 = output
                    act = nn.ReLU()
                    output = act(input2)
                elif (atype == "SIGMOID"):
                    input2 = output
                    act = nn.Sigmoid()
                    output = act(input2)
                elif (atype == "SOFTMAX"):
                    input2 = output
                    act = nn.Softmax()
                    output = act(input2)
                else:
                    print("ERR| unkown activation type.")
                    exit(-42)

                # print("\nkernels weights:"); print(conv.weight)

                # print("\nbias:"); print(conv.bias)

                print("\ninputs data:"); print(input)
                # print("\nintermediate data before activation:"); print(input2)
                print("\noutputs data:"); print(output)

                # save/dump knl, inputs, outputs to CSV files
                # print("Total nb weights" + str(len(conv.weight.flatten().tolist())))
                # open(WEIGHTS_CSV_FILEPATH, 'a').write(
                #         "channel1" + '.weight,' + ','.join(map(str,conv.weight.flatten().tolist()))+"\n"
                #         + "channel1" + '.bias,' + ','.join(map(str,conv.bias.flatten().tolist()))+"\n"
                #     )
                open(INPUTS_SHAPE_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,inputShape))+"\n")
                open(INPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,input.data.flatten().tolist()))+"\n")
                open(WEIGHTS_CSV_FILEPATH, 'a').write(
                        layer.name + '.weight,' + ','.join(map(str,conv.weight.flatten().tolist()))+"\n"
                        + layer.name + '.bias,' + ','.join(map(str,conv.bias.flatten().tolist()))+"\n"
                    )
                # open(OUTPUTS_CSV_FILEPATH, 'a').write("channel1" + ',' + ','.join(map(str,output.data.flatten().tolist()))+"\n")
                open(OUTPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,output.data.flatten().tolist()))+"\n")
                # finaly next layer input become this layer output
                input = output


            if (ltype=='Pooling'):
                print("\t" + "pool: " + str(p.pool))
                print("\t" + "kernel_size: " + str(p.kernel_size))
                print("\t" + "stride: " + str(p.stride))
                if (p.pool == "MAX"):
                    pool = nn.MaxPool2d(kernel_size=p.kernel_size, stride=p.stride, padding=0, dilation=1, return_indices=False, ceil_mode=False)
                # elif (p.pool== "MIN"):
                #     pool = nn.MinPool2d(kernel_size=p.kernel_size, stride=p.stride, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)
                elif (p.pool== "AVG"):
                    pool = nn.AvgPool2d(kernel_size=p.kernel_size, stride=p.stride, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)
                else:
                    print("ERR| unkown pooling type.")
                    exit(-42)


                output = pool(input)
                if (atype == "RELU"):
                    input2 = output
                    act = nn.ReLU()
                    output = act(input2)
                elif (atype == "SIGMOID"):
                    input2 = output
                    act = nn.Sigmoid()
                    output = act(input2)
                elif (atype == "SOFTMAX"):
                    print("WARNING/CAUTION torch softmax have to be tweak to comply with what we(really?) want.")
                    input2 = output
                    # act = nn.Softmax(dim=1)
                    # output = act(input2)
                    # print("\nintermediate data before activation:"); print(act(input2))
                    output = input2.view(-1).softmax(0).view(*input2.shape)
                elif (atype == "NONE"):
                    print("NONE activation.")
                else:
                    print("ERR| unkown activation.")
                    exit(-42)


                # print("\ninputs data of " + str(input.size()) + ":"); print(input)
                # print("\nintermediate data before activation of " + str(input2.size()) + ":"); print(input2)
                # print("\noutputs data of " + str(output.size()) + ":"); print(output)



                inputShape = list(reversed(list(input.size())))
                # print(inputShape)
                open(INPUTS_SHAPE_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,inputShape))+"\n")
                open(INPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,input.data.flatten().tolist()))+"\n")
                # open(WEIGHTS_CSV_FILEPATH, 'a').write(
                #         layer.name + '.weight,' + ','.join(map(str,conv.weight.flatten().tolist()))+"\n"
                #         + layer.name + '.bias,' + ','.join(map(str,conv.bias.flatten().tolist()))+"\n"
                #     )
                open(OUTPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,output.data.flatten().tolist()))+"\n")
                # finaly next layer input become this layer output
                input = output


            if (ltype=='InnerProduct'):
                print("\t" + "num_output: " + str(p.num_output))
                # print("******************************************")
                # output = torch.flatten(input)

                # output = torch.reshape(input, (1, input.nelement()))
                # fc_weights =  torch.randn(p.num_output, output.nelement())
                # output = torch.inner(output, fc_weights)
                # fc_bias = torch.randn(p.num_output)
                # TODO apply bias

                fc = nn.Linear(input.nelement(), p.num_output)

                output = fc(input.flatten())
                # print(output)
                # print("******************************************")
                if (atype == "RELU"):
                    input2 = output
                    act = nn.ReLU()
                    output = act(input2)
                elif (atype == "SIGMOID"):
                    input2 = output
                    act = nn.Sigmoid()
                    output = act(input2)
                elif (atype == "SOFTMAX"):
                    print("WARNING/CAUTION torch softmax have to be tweak to comply with what we(really?) want.")
                    input2 = output
                    # act = nn.Softmax(dim=1)
                    # output = act(input2)
                    # print("\nintermediate data before activation:"); print(act(input2))
                    output = input2.view(-1).softmax(0).view(*input2.shape)
                elif (atype == "NONE"):
                    print("NONE activation.")
                else:
                    print("ERR| unkown activation.")
                    exit(-42)


                # print("\nweights of " + str(fc.weight.size()) + ":"); print(fc.weight)
                # print("\fc_bias:"); print(fc.bias)
                # print("\ninputs data of " + str(input.size()) + ":"); print(input)
                # print("\nintermediate data before activation of " + str(input2.size()) + ":"); print(input2)
                # print("\noutputs data of " + str(output.size()) + ":"); print(output)

                inputShape = list(reversed(list(input.size())))
                # print(inputShape)
                open(INPUTS_SHAPE_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,inputShape))+"\n")
                open(INPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,input.data.flatten().tolist()))+"\n")
                open(WEIGHTS_CSV_FILEPATH, 'a').write(
                        # layer.name + '.weight,' + ','.join(map(str,fc_weights.flatten().tolist()))+"\n"
                        # + layer.name + '.bias,' + ','.join(map(str,fc_bias.flatten().tolist()))+"\n"
                        layer.name + '.weight,' + ','.join(map(str,fc.weight.flatten().tolist()))+"\n"
                        + layer.name + '.bias,' + ','.join(map(str,fc.bias.flatten().tolist()))+"\n"
                    )
                open(OUTPUTS_CSV_FILEPATH, 'a').write(layer.name + ',' + ','.join(map(str,output.data.flatten().tolist()))+"\n")
                # finaly next layer input become this layer output
                input = output


            # lets just consider the 1st conv layer for now
            # break
    print()
    print("---------------------------------------------------------------------------")            
    print("Generation done:")
    print("  With the model description file: " + MODEL_DESCRIPTION_JSON_FILE_PATH)
    print("  And for inputs shape: " + str(input_width)+"x"+ str(input_height)+"x"+ str(input_channels))
    print("You can now find the new generated reference datasets in these files:")
    print("  used inputs shape: " + INPUTS_SHAPE_CSV_FILEPATH)    
    print("  generated inputs: " + INPUTS_CSV_FILEPATH)    
    print("  generated weights: " + WEIGHTS_CSV_FILEPATH)    
    print("  generated outputs: " + OUTPUTS_CSV_FILEPATH)    
    print("---------------------------------------------------------------------------")            
    print()





#############################################################################
# little helpers funcs should be here
def logerr(errmsg):
    print("ERR| " + errmsg)


#############################################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", help="Input model description file path")
    parser.add_argument("-d", help="Output directory path for the generated dataset")
    parser.add_argument("-W", help="Width")
    parser.add_argument("-H", help="Height")
    parser.add_argument("-C", help="Channels")
    args = parser.parse_args()

    print("python|Nom du fichier :", args.f)
    if args.f:
        jsonModelDescFilePath = args.f
    else:
        jsonModelDescFilePath = MODEL_DESCRIPTION_JSON_FILE_PATH
    if args.d:
        PATH = args.d
        if (  not PATH.endswith('/')):
            PATH = PATH + '/'
    if args.W:
        input_width = int(args.W)
    if args.H:
        input_height = int(args.H)
    if args.C:
        input_channels = int(args.C)


    INPUTS_SHAPE_CSV_FILEPATH   = PATH + 'rng_ref_inputs_shape.csv'
    INPUTS_CSV_FILEPATH         = PATH + 'rng_ref_inputs.csv'
    WEIGHTS_CSV_FILEPATH        = PATH + 'rng_ref_weights.csv'
    OUTPUTS_CSV_FILEPATH        = PATH + 'rng_ref_outputs.csv'

    generate_ref_and_test_dataset(jsonModelDescFilePath)
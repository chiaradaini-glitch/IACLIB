
### conv2d
def get_convolution_params(params):
    # print(get_convolution_params.__name__)
    # print(params)
    # num_output = params["num_output"]
    # kernel_size = params["kernel_size"]
    # stride = params["stride"]
    # pad = params["pad"]
    num_output = params.num_output
    kernel_size = params.kernel_size
    stride = params.stride
    pad = params.pad
    return num_output, kernel_size, stride, pad

def get_convolution_stats(params):
    num_output, kernel_size, stride, pad = get_convolution_params(params)
    # print(params)
    n_ops = 1
    return n_ops



### pooling
def get_pooling_params(params):
    print(get_pooling_params.__name__)
    print(params)

def get_pooling_stats(params):
    # num_output, kernel_size, stride, pad = get_convolution_params(params)
    # print(params)
    n_ops = 1
    return n_ops


### fully connected (AKA? "innerproduct")
def get_innerproduct_params(params):
    print(get_innerproduct_params.__name__)
    print(params)

def get_innerproduct_stats(params):
    # num_output, kernel_size, stride, pad = get_convolution_params(params)
    # print(params)
    n_ops = 1
    return n_ops

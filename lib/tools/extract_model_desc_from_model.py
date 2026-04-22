import torch
import torch.nn as nn
from torchsummary import summary
import json

# WIP WIP WIP WIP
# Not functional yet

from prettytable import PrettyTable

def count_parameters(model):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        params = parameter.numel()
        table.add_row([name, params])
        total_params+=params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params


def unwrap_model(model):
    for i in children(model):
        if isinstance(i, nn.Sequential): unwrap_model(i)
        else: l.append(i)

def introspect_model(model):
    for k in model.keys():
        print(k)

def model2json(model):
    # for module in model.modules():
    #     print(module)

    # named_layers = dict(model.named_modules())
    # json.dumps(named_layers)

    l = []
    # unwrap_model(model)            
    print(l)


    # l = [module for module in model.modules() if not isinstance(module, nn.Sequential)]
    # for name, parameter in model.named_parameters():
    #     if not parameter.requires_grad: continue
    #     params = parameter.numel()
    #     table.add_row([name, params])
    #     total_params+=params
    # print(table)
    # print(f"Total Trainable Params: {total_params}")
    # return total_params

# import json
# food_ratings = {"organic dog food": 2, "human food": 10}
# json.dumps(food_ratings)


# model_filename = 'mnist_lenet.pt'
# model_filename = 'mindspore_model.ckpt'
# model_filename = 'lenet.ckpt'
# model_filename = 'lenet_mnist_model_full.pth'

# model_filename = 'lenet_mnist_model_scripted.pth'
model_filename = 'lenet_mnist_model.pth'

model_path = '/home/ari/dev/models/' + model_filename

model = torch.load(model_path)
# model = torch.jit.load(model_path)
print(model.keys())
model.eval()
print(model.state_dict())
# print(model)


# print(model)
# count_parameters(model)
introspect_model(model)
# model2json(model)










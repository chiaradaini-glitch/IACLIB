import os
import random

def generate_cnn_config():
    """Generates a CNN configuration string with random layers, ensuring correct bottom/top connections."""

    num_conv_layers = random.randint(2, 4)
    num_pool_layers = random.randint(2, 4)
    num_fc_layers = random.randint(2, 4)

    config_lines = ["network {"]

    # This variable will always hold the 'top' name of the *previously added* layer
    current_input_layer_name = "data" 
    
    # We'll generate as many (conv, pool) pairs as the minimum of num_conv_layers and num_pool_layers
    num_conv_pool_pairs = min(num_conv_layers, num_pool_layers)

    for i in range(1, num_conv_pool_pairs + 1):
        conv_name = f"conv{i}"
        pool_name = f"pool{i}"
        
        # --- Convolution Layer ---
        config_lines.append(f"  layer {{")
        config_lines.append(f'    name: "{conv_name}"')
        config_lines.append(f'    type: "Convolution"')
        config_lines.append(f'    activation: RELU')
        config_lines.append(f'    bottom: "{current_input_layer_name}"') # Connects from the previous layer's top
        config_lines.append(f'    top: "{pool_name}"') # Conv always feeds directly into its corresponding Pool
        config_lines.append(f'    convolution_param {{')
        config_lines.append(f'      num_output: {random.randint(4, 32)}')
        config_lines.append(f'      kernel_size: 3')
        config_lines.append(f'      stride: {random.randint(1, 2)}')
        config_lines.append(f'      pad: {random.randint(0, 2)}')
        config_lines.append(f'    }}')
        config_lines.append(f'  }}')
        
        # Update current_input_layer_name for the next layer (the pool layer)
        current_input_layer_name = conv_name

        # --- Pooling Layer ---
        config_lines.append(f"  layer {{")
        config_lines.append(f'    name: "{pool_name}"')
        config_lines.append(f'    type: "Pooling"')
        config_lines.append(f'    activation: RELU')
        config_lines.append(f'    bottom: "{conv_name}"') # Pool's bottom is the preceding Conv's name
        
        # Determine the 'top' for this pooling layer
        # If this is the last (conv, pool) pair, and there are remaining conv layers, 
        # its top goes to the next conv. Otherwise, if no more convs, it goes to fc1 or output.
        if i == num_conv_pool_pairs and num_conv_layers > num_pool_layers:
            pool_top = f"conv{i+1}" # Connects to the first "extra" conv layer
        elif i == num_conv_pool_pairs: # This is the absolute last pool layer
            pool_top = "fc1" if num_fc_layers > 0 else "output" # Fallback to output if no FCs
        else:
            pool_top = f"conv{i+1}" # This pool's top feeds the next conv in the alternating sequence

        config_lines.append(f'    top: "{pool_top}"') 
        config_lines.append(f'    pooling_param {{')
        config_lines.append(f'      pool: MAX')
        config_lines.append(f'      kernel_size: 2')
        config_lines.append(f'      stride: {random.randint(1, 2)}')
        config_lines.append(f'    }}')
        config_lines.append(f'  }}')
        
        # Update current_input_layer_name for the next block (either a conv or an fc)
        current_input_layer_name = pool_name

    # Handle remaining Conv layers if num_conv_layers > num_pool_layers
    # These extra conv layers will NOT be followed by pool layers due to the alternating rule
    if num_conv_layers > num_pool_layers:
        for i in range(num_pool_layers + 1, num_conv_layers + 1):
            conv_name = f"conv{i}"
            
            config_lines.append(f"  layer {{")
            config_lines.append(f'    name: "{conv_name}"')
            config_lines.append(f'    type: "Convolution"')
            config_lines.append(f'    activation: RELU')
            config_lines.append(f'    bottom: "{current_input_layer_name}"') # Connects from previous layer
            
            # If this is the very last conv layer, it connects to the first FC or output
            if i == num_conv_layers:
                conv_top = "fc1" if num_fc_layers > 0 else "output"
            else:
                conv_top = f"conv{i+1}" # Connect to the next extra conv layer
            
            config_lines.append(f'    top: "{conv_top}"')
            config_lines.append(f'    convolution_param {{')
            config_lines.append(f'      num_output: {random.randint(4, 32)}')
            config_lines.append(f'      kernel_size: 3')
            config_lines.append(f'      stride: {random.randint(1, 2)}')
            config_lines.append(f'      pad: {random.randint(0, 2)}')
            config_lines.append(f'    }}')
            config_lines.append(f'  }}')
            current_input_layer_name = conv_top # Update for next iteration or FC connection

    # --- Fully Connected Layers ---
    # The 'bottom' of the first FC layer will be the 'top' of the last Conv or Pool layer generated
    # This is already correctly set by current_input_layer_name at this point.

    for i in range(1, num_fc_layers + 1):
        fc_name = f"fc{i}"
        
        # Determine the 'top' for the current FC layer
        if i < num_fc_layers:
            fc_top = f"fc{i+1}"
        else:
            fc_top = "output" # Last FC layer always connects to "output"

        config_lines.append(f"  layer {{")
        config_lines.append(f'    name: "{fc_name}"')
        config_lines.append(f'    type: "InnerProduct"')
        config_lines.append(f'    activation: SOFTMAX' if i == num_fc_layers else f'    activation: RELU') 
        config_lines.append(f'    bottom: "{current_input_layer_name}"') # Connects from previous layer
        config_lines.append(f'    top: "{fc_top}"')
        config_lines.append(f'    inner_product_param {{')
        config_lines.append(f'      num_output: {random.randint(2, 64)}')
        config_lines.append(f'    }}')
        config_lines.append(f'  }}')
        current_input_layer_name = fc_top # Update for the next FC layer

    config_lines.append("}")
    return "\n".join(config_lines)

# Create a directory to store the generated files
output_dir = "cnn_configs" # Changed directory name to avoid conflicts
os.makedirs(output_dir, exist_ok=True)

# Generate 20 files
for i in range(1, 21):
    file_name = os.path.join(output_dir, f"cnn_config_{i:02d}.dat")
    with open(file_name, "w") as f:
        f.write(generate_cnn_config())

print(f"\nSuccessfully generated 20 CNN configuration files in the '{output_dir}' directory.")
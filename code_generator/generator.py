# # What do I want my code to do?

# # 1. Load a JSON file containing function definitions.
#     # 1.1 First it has loop through the tasks
#     # 1.2 Then it has to recognize the layer type
#     # 1.3 It has to read the pixels and weights that it has to load
#     # 1.4 Then call the functions with the correct parameters
# # 2. Generate C code based on the function definitions.
# # 3. Save the generated C code to a file.

import json
import os
from collections import defaultdict
from typing import List, Dict

def load_json(path: str) -> dict:
    with open(path, 'r') as f:
        return json.load(f)

def group_tasks_by_core(tasks: List[dict]) -> Dict[int, List[dict]]:
    cores = defaultdict(list)
    for task in tasks:
        cores[task["core"]].append(task)
    return cores

def generate_c_file(core_id: int, tasks: List[dict]) -> str:
    lines = [f'#include "generated_code.h"\n']
    lines.append(f"// Core {core_id} - {len(tasks)} task(s)\n")

    for task in tasks:
        lines.append(f"void task_{task['id']}(void *pvParameters) {{")
        lines.append(f"    TickType_t xLastWakeTime = xTaskGetTickCount();")
        lines.append(f"    const TickType_t xPeriod = pdMS_TO_TICKS({task['period']});")
        lines.append("")
        lines.append(f"    for (;;) {{")
        lines.append(f"        // Task ID: {task['id']}")
        lines.append(f"        // Layer type: {task['layer_type']}")
        lines.append(f"        // WCET: {task['wcet']} ticks")
        lines.append("")

        if task["layer_type"] == 0:  # Convolution
            lines.append(f"        conv_raw(")
            lines.append(f"            input,")
            lines.append(f"            output,")
            lines.append(f"            weights,")
            lines.append(f"            biases,")
            lines.append(f"            in_w, in_h, in_c,")
            lines.append(f"            out_w, out_h, out_c,")
            lines.append(f"            kernel_size,")
            lines.append(f"            stride,")
            lines.append(f"            padding")
            lines.append(f"        );")

        elif task["layer_type"] == 1:  # Pooling
            lines.append(f"        pooling_raw(")
            lines.append(f"            input,")
            lines.append(f"            output,")
            lines.append(f"            weights,")
            lines.append(f"            biases,")
            lines.append(f"            in_w, in_h, in_c,")
            lines.append(f"            out_w, out_h, out_c,")
            lines.append(f"            kernel_size,")
            lines.append(f"            stride,")
            lines.append(f"            padding")
            lines.append(f"        );")

        elif task["layer_type"] == 2:  # Fully connected
            lines.append(f"        fc_raw(")
            lines.append(f"            input,")
            lines.append(f"            output,")
            lines.append(f"            weights,")
            lines.append(f"            biases,")
            lines.append(f"            in_w, in_h, in_c,")
            lines.append(f"            out_w, out_h, out_c,")
            lines.append(f"            kernel_size,")
            lines.append(f"            stride,")
            lines.append(f"            padding")
            lines.append(f"        );")
        else:
            lines.append("        // Unknown layer type")

        lines.append("")
        lines.append(f"        vTaskDelayUntil(&xLastWakeTime, xPeriod);")
        lines.append(f"    }}")
        lines.append("}\n")

    return "\n".join(lines)

def generate_model_init_c(output_path: str = "generated_code.c"):
    lines = []
    lines.append('#include "generated_code.h"')
    lines.append('')
    lines.append('CNN *cnn;')
    lines.append('')
    lines.append('void init_model() {')
    lines.append('    int nb_classes = 2;  // or adjust if needed')
    lines.append('    CNN cnn = read_model("model_path.json", IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_DEPTH, nb_classes);')
    lines.append('    read_weights(cnn, "weights_path.json");')
    lines.append('}')
    lines.append('')

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"[+] Generated model init code: {output_path}")

def generate_header_file(tasks: List[dict]) -> str:
    lines = [
        "#ifndef GENERATED_CODE_H",
        "#define GENERATED_CODE_H\n"
    ]
    lines.append(f"#include <FreeRTOS.h>")
    lines.append(f"#include <task.h>")
    lines.append('#include "tools.h" // This .h is in IACLIB')
    lines.append('')
    lines.append('CNN *cnn;')
    lines.append('')
    lines.append('// Function declarations')
    lines.append('void init_model();')

    for task in tasks:
        lines.append(f"void task_{task['id']}(void *pvParameters);")
    lines.append("\n#endif")
    return "\n".join(lines)

def save_code(filename: str, content: str):
    with open(filename, 'w') as f:
        f.write(content)

def generate_all_code(json_path: str, output_dir: str = "./out"):
    os.makedirs(output_dir, exist_ok=True)

    data = load_json(json_path)
    tasks = data["tasks"]
    grouped = group_tasks_by_core(tasks)

    for core_id, task_list in grouped.items():
        core_c_code = generate_c_file(core_id, task_list)
        save_code(os.path.join(output_dir, f"core_{core_id}.c"), core_c_code)

    header_code = generate_header_file(tasks)
    save_code(os.path.join(output_dir, "generated_code.h"), header_code)
    generate_model_init_c(os.path.join(output_dir, "generated_code.c"))

    print(f"✅ Generated code for {len(grouped)} core(s) in '{output_dir}/'")

if __name__ == "__main__":
    generate_all_code("output.json")
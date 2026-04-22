#include "generated_code.h"

// Core 5 - 1 task(s)

void task_3(void *pvParameters) {
    TickType_t xLastWakeTime = xTaskGetTickCount();
    const TickType_t xPeriod = pdMS_TO_TICKS(7000);

    for (;;) {
        // Task ID: 3
        // Layer type: 0
        // WCET: 4158 ticks

        conv_raw(
            input,
            output,
            weights,
            biases,
            in_w, in_h, in_c,
            out_w, out_h, out_c,
            kernel_size,
            stride,
            padding
        );

        vTaskDelayUntil(&xLastWakeTime, xPeriod);
    }
}

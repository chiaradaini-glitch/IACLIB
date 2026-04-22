#include "generated_code.h"

// Core 2 - 1 task(s)

void task_2(void *pvParameters) {
    TickType_t xLastWakeTime = xTaskGetTickCount();
    const TickType_t xPeriod = pdMS_TO_TICKS(7000);

    for (;;) {
        // Task ID: 2
        // Layer type: 1
        // WCET: 4056 ticks

        pooling_raw(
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

#include <md/temperature_schedulers/ConstantScheduler.hpp>
#include <md/core/constant.h>
#include <md/core/device_constant.cuh>
#include <iostream>

namespace md::temperature_schedulers {
    ConstantScheduler::ConstantScheduler(float target_temperature): target_temperature_(target_temperature) {
        CUDA_CHECK(cudaMemcpyToSymbol(c_target_temperature, &this->target_temperature_, sizeof(float), 0, cudaMemcpyHostToDevice));
    }
}
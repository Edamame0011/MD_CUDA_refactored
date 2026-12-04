#pragma once

#include <iostream>

namespace md {
    extern float boltzmann_constant;
    extern float conversion_factor;

    constexpr int NUM_THREADS = 256;
    constexpr int WARP_SIZE = 32;
    constexpr int TILE_SIZE = 8;

    template <typename T>
    struct DevicePointer3 {
        T* x = nullptr;
        T* y = nullptr;
        T* z = nullptr;

        void malloc(int size);
        void copy(const T* h_x, const T* h_y, const T* h_z, int size);
        void free();
    };

    struct StepFlags {
        bool rescale_cell = false;
        bool calc_virial = false;
        bool calc_energy = false;

        friend constexpr StepFlags operator|(const StepFlags& lhs, const StepFlags& rhs) noexcept {
            return {
                lhs.rescale_cell || rhs.rescale_cell,
                lhs.calc_virial  || rhs.calc_virial,
                lhs.calc_energy  || rhs.calc_energy
            };
        }
    };
}

// CUDAエラーチェック用マクロ
#define CUDA_CHECK(call) \
    do { \
        const cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                                        << "\nCall: " << #call \
                                        << "\nFile: " << __FILE__ \
                                        << "\nLine: " << __LINE__ \
                                        << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)

// インスタンス化用マクロ
#define INSTANTIATE_KERNEL(kernel) \
    template __global__ decltype(kernel) kernel;

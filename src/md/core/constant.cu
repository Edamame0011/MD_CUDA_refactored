#include <md/core/constant.h>

namespace md {
    float boltzmann_constant;
    float conversion_factor;

    template <typename T>
    void DevicePointer3<T>::malloc(int size) {
        T* pointer;
        cudaMalloc(&pointer, 3 * size * sizeof(T));
        this->x = pointer;
        this->y = pointer + size;
        this->z = pointer + 2 * size;
    }

    template <typename T>
    void DevicePointer3<T>::free() {
        cudaFree(this->x);
    }

    template <typename T>
    void DevicePointer3<T>::copy(const T* h_x, const T* h_y, const T* h_z, int size) {
        cudaMemcpy(this->x, h_x, size * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(this->y, h_y, size * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(this->z, h_z, size * sizeof(T), cudaMemcpyHostToDevice);
    }

    template struct DevicePointer3<float>;
    template struct DevicePointer3<int>;
}
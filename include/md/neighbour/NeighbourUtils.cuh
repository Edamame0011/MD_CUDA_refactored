#pragma once

#include <md/core/constant.h>
#include <md/core/State.hpp>

namespace md {
    namespace neighbour {
        struct Top2 {
            float max1, max2;

            __host__ __device__ Top2() : max1(0.0f), max2(0.0f) {}
            __host__ __device__ Top2(float m1) : max1(m1), max2(0.0f) {}
            __host__ __device__ Top2(float m1, float m2) : max1(m1), max2(m2) {}
        };

        struct CalcDist {
            DevicePointer3<float> pos;
            DevicePointer3<float> nl_conf;
            const float* __restrict__ lattice;
            const float* __restrict__ lattice_inv;

            CalcDist(
                DevicePointer3<float> _pos, 
                DevicePointer3<float> _nl_conf, 
                const float* _lattice, 
                const float* _lattice_inv
            ) : pos(_pos), nl_conf(_nl_conf), lattice(_lattice), lattice_inv(_lattice_inv) {}

            __host__ __device__ Top2 operator () (const int idx) const {
                auto dx = pos.x[idx] - nl_conf.x[idx];
                auto dy = pos.y[idx] - nl_conf.y[idx];
                auto dz = pos.z[idx] - nl_conf.z[idx];

                // PBC補正
                md::apply_pbc_device_kernel(&dx, &dy, &dz, lattice, lattice_inv);

                float dist_sq = dx * dx + dy * dy + dz * dz;

                return Top2(dist_sq);
            }
        };

        // 2つのTop2オブジェクトから新たな一つのTop2オブジェクトを作成
        struct MergeTop2 {
            __host__ __device__ Top2 operator () (const Top2& a, const Top2& b) const {
                float max1 = fmaxf(a.max1, b.max1);
                float max2 = fmaxf(fminf(a.max1, b.max1), fmaxf(a.max2, b.max2));
                return Top2(max1, max2);
            }
        };

        template <bool use_graph>
        __global__ void generate_nl_kernel(
            bool* flag, 
            const DevicePointer3<float> pos, 
            float* __restrict__ lattice, 
            float* __restrict__ lattice_inv, 
            const DevicePointer3<float> nl_conf, 
            const int* __restrict__ species, 
            const int num_atoms, 
            const int num_species, 
            const int max_neighbours, 
            int* __restrict__ list, 
            int* __restrict__ count, 
            const float* __restrict__  cutoff_margin_sq
        );

        template <bool use_graph>
        __global__ void generate_nl_cell_list_kernel(
            const bool* __restrict__ flag, 
            const DevicePointer3<float> pos, 
            float* __restrict__ lattice, 
            float* __restrict__ lattice_inv, 
            const int* __restrict__ species, 
            const int num_atoms, 
            const int num_species, 
            const int max_neighbours, 
            const int Mx, 
            const int My, 
            const int Mz, 
            int* __restrict__ list, 
            int* __restrict__ count, 
            const int* __restrict__ cell_id, 
            const int* __restrict__ cell_start_idx, 
            const float* __restrict__ cutoff_margin_sq
        );

        template <bool use_graph>
        __global__ void update_nl_conf_kernel(
            const bool* __restrict__ flag, 
            const DevicePointer3<float> pos, 
            DevicePointer3<float> nl_conf, 
            int num_atoms
        );

        __global__ void check_top2(
            Top2* top2, 
            bool* flag, 
            float margin_sq
        );

        template <bool use_graph>
        __global__ void calc_cell_id_kernel(
            const bool* flag, 
            const DevicePointer3<float> pos, 
            float* __restrict__ lattice, 
            float* __restrict__ lattice_inv, 
            int* __restrict__ cell_id, 
            int* __restrict__ perm, 
            const int num_atoms, 
            const int Mx, 
            const int My, 
            const int Mz, 
            const float cell_size_inv_x, 
            const float cell_size_inv_y, 
            const float cell_size_inv_z
        );

        __global__ void calc_cell_start_kernel(
            const bool* flag, 
            const int* sorted_cell_id,
            int* cell_start_idx,
            int N,
            int num_cells
        );
    }
}
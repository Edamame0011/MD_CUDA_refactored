#include <md/neighbour/CellList.hpp>

#include <md/core/State.hpp>
#include <cub/cub.cuh>
#include <thrust/binary_search.h>
#include <md/core/constant.h>

namespace md {
    CellList::CellList(std::array<int, 3> M, State* state)
    : M_(M) {
        // バッファが確保されていなければ確保する。
        state->malloc_buffer();
        
        const auto N = state->n_atoms_;
        std::vector<float> h_lattice(3);
        cudaMemcpy(&h_lattice, state->cell_.lattice, 3 * sizeof(float), cudaMemcpyDeviceToHost);

        num_cells_ = M[0] * M[1] * M[2];
        for (size_t i = 0; i < 3; i ++) {
            cell_size_[i] = (float)(h_lattice[i] / M[i]);
        }

        cell_id_.resize(N);
        perm_.resize(N);
        sorted_cell_id_.resize(N);
        sorted_perm_.resize(N);
        cell_start_idx_.resize(num_cells_ + 1);

        // cubのバッファを確保
        cub::DeviceRadixSort::SortPairs(
            d_temp_storage, 
            temp_storage_bytes, 
            thrust::raw_pointer_cast(cell_id_.data()), 
            thrust::raw_pointer_cast(sorted_cell_id_.data()), 
            thrust::raw_pointer_cast(perm_.data()), 
            thrust::raw_pointer_cast(sorted_perm_.data()), 
            N
        );

        CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    }

    CellList::~CellList() {
        CUDA_CHECK(cudaFree(d_temp_storage));
    }

    namespace neighbour {
        template <bool use_graph>
        CellListImpl<use_graph>::CellListImpl(std::array<int, 3> M, State* state) : CellList(M, state) {}

        template <bool use_graph>
        void CellListImpl<use_graph>::generate(State* state, SimState& simstate, bool* flag) {
            auto n_atoms = state->n_atoms_;
            int num_blocks = (n_atoms + NUM_THREADS - 1) / NUM_THREADS;

            int* cell_id_ptr = thrust::raw_pointer_cast(cell_id_.data());
            int* perm_ptr = thrust::raw_pointer_cast(perm_.data());

            calc_cell_id_kernel<use_graph><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                flag, 
                state->particle_.pos, 
                state->cell_.lattice, 
                state->cell_.lattice_inv, 
                cell_id_ptr, 
                perm_ptr, 
                n_atoms, 
                M_[0], 
                M_[1], 
                M_[2], 
                1.0f / cell_size_[0], 
                1.0f / cell_size_[1], 
                1.0f / cell_size_[2]
            );
        }

        template <bool use_graph>
        void CellListImpl<use_graph>::sort(State* state, SimState& simstate, bool* flag) {
            auto n_atoms = state->n_atoms_;

            int* cell_id_ptr = thrust::raw_pointer_cast(cell_id_.data());
            int* perm_ptr = thrust::raw_pointer_cast(perm_.data());
            int* sorted_cell_id_ptr = thrust::raw_pointer_cast(sorted_cell_id_.data());
            int* sorted_perm_ptr = thrust::raw_pointer_cast(sorted_perm_.data());
            int* cell_start_idx_ptr = thrust::raw_pointer_cast(cell_start_idx_.data());

            cub::DeviceRadixSort::SortPairs(
                d_temp_storage, 
                temp_storage_bytes, 
                cell_id_ptr, 
                sorted_cell_id_ptr, 
                perm_ptr, 
                sorted_perm_ptr,  
                n_atoms,
                0,
                sizeof(int) * 8,
                simstate.stream
            );

            if constexpr (use_graph) {
                state->reorder(sorted_perm_ptr, simstate.stream, true, flag);
                state->overwrite_buffer(flag, simstate.stream);

                int num_blocks_cell = (num_cells_ + NUM_THREADS) / NUM_THREADS;
                calc_cell_start_kernel<<<num_blocks_cell, NUM_THREADS, 0, simstate.stream>>>(
                    flag, 
                    sorted_cell_id_ptr, 
                    cell_start_idx_ptr, 
                    n_atoms, 
                    num_cells_
                );

            } else {
                state->reorder(sorted_perm_ptr, simstate.stream, false, flag);
                state->swap_buffer();
                // セルの始まり・終わりの位置を取得
                thrust::counting_iterator<int> search_begin(0);
                thrust::lower_bound(
                    thrust::cuda::par_nosync.on(simstate.stream), 
                    sorted_cell_id_.begin(), 
                    sorted_cell_id_.begin() + n_atoms, 
                    search_begin, 
                    search_begin + num_cells_ + 1, 
                    cell_start_idx_.begin()
                );
            }
        }

        template class CellListImpl<true>;
        template class CellListImpl<false>;
    }
}
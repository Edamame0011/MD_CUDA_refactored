#include <md/neighbour/NeighbourList.hpp>
#include <md/neighbour/NeighbourUtils.cuh>
#include <md/neighbour/CellList.hpp>
#include <md/core/State.hpp>

#include <md/core/constant.h>

using Top2 = md::neighbour::Top2;

namespace md {
    NeighbourList::NeighbourList(int n_atoms, int n_species, int max_neighbours, float margin) : max_neighbours_(max_neighbours), margin_(margin) {
        CUDA_CHECK(cudaMalloc(&this->nl_conf_.x, n_atoms * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&this->nl_conf_.y, n_atoms * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&this->nl_conf_.z, n_atoms * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&this->top2_, sizeof(Top2)));

        list_.resize(n_atoms * max_neighbours_);
        count_.resize(n_atoms);

        this->num_species_ = n_species;
    }

    NeighbourList::~NeighbourList() {
        CUDA_CHECK(cudaFree(this->nl_conf_.x));
        CUDA_CHECK(cudaFree(this->nl_conf_.y));
        CUDA_CHECK(cudaFree(this->nl_conf_.z));
        CUDA_CHECK(cudaFree(this->top2_));
    }

    void NeighbourList::init_cutoff(const std::vector<float>& cutoff_) {
        const size_t n_pairs = cutoff_.size();
        if(num_species_ != (int)std::sqrt(n_pairs)) {
            throw std::runtime_error("cutoffの要素数は原子種^2である必要があります。");
        }

        std::vector<float> h_cutoff_margin_sq(n_pairs);
        for (int i = 0; i < n_pairs; i ++) {
            const float cutoff_margin = cutoff_[i] + margin_;
            h_cutoff_margin_sq[i] = cutoff_margin * cutoff_margin;
        }
        // GPUへ転送
        cutoff_margin_sq_ = h_cutoff_margin_sq;
    }

    namespace neighbour {
        template <bool use_graph, bool use_cell_list>
        NeighbourListImpl<use_graph, use_cell_list>::NeighbourListImpl(int n_atoms, int n_species, int max_neighbours, std::vector<float> cutoff, float margin)
        : NeighbourList(n_atoms, n_species, max_neighbours, margin) {
            if constexpr (use_graph) {
                cudaMalloc(&this->flag_, sizeof(bool));
                cudaMemset(this->flag_, 1, sizeof(bool));
            } else {
                this->flag_ = new bool(true);
            }
            NeighbourList::init_cutoff(cutoff);
        }

        template <bool use_graph, bool use_cell_list>
        NeighbourListImpl<use_graph, use_cell_list>::~NeighbourListImpl() {
            cudaFree(d_temp_storage_);

            if constexpr (use_graph) {
                cudaFree(this->flag_);
            } else {
                delete this->flag_;
            }
        }

        template <bool use_graph, bool use_cell_list>
        void NeighbourListImpl<use_graph, use_cell_list>::generate(State* state, SimState& simstate) {
            auto N = state->n_atoms_;
            int update_nl_conf_num_blocks = (N + NUM_THREADS - 1) / NUM_THREADS;

            // NLの作成
            if constexpr (use_cell_list) {
                // clの作成
                this->cell_list_->generate(state, simstate, flag_);
                this->cell_list_->sort(state, simstate, flag_);

                constexpr int num_tiles = NUM_THREADS / TILE_SIZE;
                int generate_nl_num_blocks = (N + num_tiles - 1) / num_tiles;
                
                generate_nl_cell_list_kernel<use_graph><<<generate_nl_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                    this->flag_, 
                    state->particle_.pos, 
                    state->cell_.lattice, 
                    state->cell_.lattice_inv, 
                    state->particle_.species, 
                    N, 
                    num_species_, 
                    max_neighbours_, 
                    this->cell_list_->get_M()[0], 
                    this->cell_list_->get_M()[1], 
                    this->cell_list_->get_M()[2], 
                    thrust::raw_pointer_cast(list_.data()), 
                    thrust::raw_pointer_cast(count_.data()), 
                    this->cell_list_->get_cell_id(), 
                    this->cell_list_->get_cell_start_idx(), 
                    thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                );

                update_nl_conf_kernel<use_graph><<<update_nl_conf_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                    this->flag_, 
                    state->particle_.pos, 
                    nl_conf_, 
                    N
                );

            } else {
                int num_warps = NUM_THREADS / WARP_SIZE;
                int num_blocks = (N + num_warps - 1) / num_warps;
                generate_nl_kernel<use_graph><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                    this->flag_, 
                    state->particle_.pos, 
                    state->cell_.lattice, 
                    state->cell_.lattice_inv, 
                    nl_conf_, 
                    state->particle_.species, 
                    N, 
                    this->num_species_, 
                    this->max_neighbours_, 
                    thrust::raw_pointer_cast(list_.data()), 
                    thrust::raw_pointer_cast(count_.data()), 
                    thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                );
            }

            // フラグの更新
            if constexpr (use_graph) {
                cudaMemsetAsync(this->flag_, 0, sizeof(bool), simstate.stream);
            } else {
                *this->flag_ = false;
            }

            // バッファの確保
            CalcDist op(
                state->particle_.pos, 
                this->nl_conf_, 
                state->cell_.lattice, 
                state->cell_.lattice_inv
            );
            thrust::counting_iterator<int> count_itr(0);
            auto trans_itr = thrust::make_transform_iterator(count_itr, op);

            cub::DeviceReduce::Reduce(
                this->d_temp_storage_, 
                this->temp_storage_bytes_, 
                trans_itr, 
                this->top2_, 
                N, 
                MergeTop2(), 
                Top2()
            );

            cudaMalloc(&d_temp_storage_, temp_storage_bytes_);
        }

        template <bool use_graph, bool use_cell_list>
        void NeighbourListImpl<use_graph, use_cell_list>::check(State* state, SimState& simstate) {
            auto N = state->n_atoms_;
            int update_nl_conf_num_blocks = (N + NUM_THREADS - 1) / NUM_THREADS;

            // 移動距離の大きい順に2粒子の移動距離を表すTop2オブジェクトを計算
            CalcDist op(
                state->particle_.pos, 
                this->nl_conf_, 
                state->cell_.lattice, 
                state->cell_.lattice_inv
            );
            thrust::counting_iterator<int> count_itr(0);
            auto trans_itr = thrust::make_transform_iterator(count_itr, op);

            cub::DeviceReduce::Reduce(
                this->d_temp_storage_, 
                this->temp_storage_bytes_, 
                trans_itr, 
                this->top2_, 
                N, 
                MergeTop2(), 
                Top2(), 
                simstate.stream
            );

            // Top2オブジェクトの移動距離が閾値を超えているか判定し、超えていたらGenerate()を呼ぶ
            if constexpr (use_graph) {
                check_top2<<<1, 1, 0, simstate.stream>>>(
                    this->top2_, 
                    this->flag_, 
                    margin_ * margin_
                );

                if constexpr (use_cell_list) {
                    this->cell_list_->generate(state, simstate, flag_);
                    this->cell_list_->sort(state, simstate, flag_);

                    constexpr int num_tiles = NUM_THREADS / TILE_SIZE;
                    int generate_nl_num_blocks = (N + num_tiles - 1) / num_tiles;

                    generate_nl_cell_list_kernel<true><<<generate_nl_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                        this->flag_, 
                        state->particle_.pos, 
                        state->cell_.lattice, 
                        state->cell_.lattice_inv, 
                        state->particle_.species, 
                        N, 
                        num_species_, 
                        max_neighbours_, 
                        this->cell_list_->get_M()[0], 
                        this->cell_list_->get_M()[1], 
                        this->cell_list_->get_M()[2], 
                        thrust::raw_pointer_cast(list_.data()), 
                        thrust::raw_pointer_cast(count_.data()), 
                        this->cell_list_->get_cell_id(), 
                        this->cell_list_->get_cell_start_idx(), 
                        thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                    );
                
                    update_nl_conf_kernel<true><<<update_nl_conf_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                        this->flag_, 
                        state->particle_.pos, 
                        nl_conf_, 
                        N
                    );

                } else {
                    int num_warps = NUM_THREADS / WARP_SIZE;
                    int num_blocks = (N + num_warps - 1) / num_warps;
                    generate_nl_kernel<true><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                        this->flag_, 
                        state->particle_.pos, 
                        state->cell_.lattice, 
                        state->cell_.lattice_inv, 
                        nl_conf_, 
                        state->particle_.species, 
                        N, 
                        this->num_species_, 
                        this->max_neighbours_, 
                        thrust::raw_pointer_cast(list_.data()), 
                        thrust::raw_pointer_cast(count_.data()), 
                        thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                    );
                }

                cudaMemsetAsync(this->flag_, 0, sizeof(bool), simstate.stream);

            } else {
                Top2 h_top2;
                cudaMemcpyAsync(&h_top2, this->top2_, sizeof(Top2), cudaMemcpyDeviceToHost, simstate.stream);
                cudaStreamSynchronize(simstate.stream);
                *this->flag_ = h_top2.max1 + h_top2.max2 + 2 * sqrtf(h_top2.max1 * h_top2.max2) > margin_ * margin_;
                if (*this->flag_) {
                    if constexpr (use_cell_list) {
                        this->cell_list_->generate(state, simstate, flag_);
                        this->cell_list_->sort(state, simstate, flag_);

                        constexpr int num_tiles = NUM_THREADS / TILE_SIZE;
                        int generate_nl_num_blocks = (N + num_tiles - 1) / num_tiles;

                        generate_nl_cell_list_kernel<false><<<generate_nl_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                            this->flag_, 
                            state->particle_.pos, 
                            state->cell_.lattice, 
                            state->cell_.lattice_inv, 
                            state->particle_.species, 
                            N, 
                            num_species_, 
                            max_neighbours_, 
                            this->cell_list_->get_M()[0], 
                            this->cell_list_->get_M()[1], 
                            this->cell_list_->get_M()[2], 
                            thrust::raw_pointer_cast(list_.data()), 
                            thrust::raw_pointer_cast(count_.data()), 
                            this->cell_list_->get_cell_id(), 
                            this->cell_list_->get_cell_start_idx(), 
                            thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                        );
                    
                        update_nl_conf_kernel<false><<<update_nl_conf_num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                            this->flag_, 
                            state->particle_.pos, 
                            nl_conf_, 
                            N
                        );

                    } else {
                        int num_warps = NUM_THREADS / WARP_SIZE;
                        int num_blocks = (N + num_warps - 1) / num_warps;
                        generate_nl_kernel<false><<<num_blocks, NUM_THREADS, 0, simstate.stream>>>(
                            this->flag_, 
                            state->particle_.pos, 
                            state->cell_.lattice, 
                            state->cell_.lattice_inv, 
                            nl_conf_, 
                            state->particle_.species, 
                            N, 
                            this->num_species_, 
                            this->max_neighbours_, 
                            thrust::raw_pointer_cast(list_.data()), 
                            thrust::raw_pointer_cast(count_.data()), 
                            thrust::raw_pointer_cast(cutoff_margin_sq_.data())
                        );
                    }

                    *this->flag_ = false;
                }
            }
        }

        template class NeighbourListImpl<true, true>;
        template class NeighbourListImpl<true, false>;
        template class NeighbourListImpl<false, true>;
        template class NeighbourListImpl<false, false>;
    }
}
#include <md/neighbour/NeighbourUtils.cuh>
#include <cooperative_groups.h>
#include <md/core/constant.h>
#include <md/neighbour/CellList.hpp>

namespace cg = cooperative_groups;

namespace md::neighbour {
    template <bool use_graph>
    __global__ void generate_nl_kernel(
        bool* flag, 
        const DeviceVec3 pos, 
        const DeviceVec3 nl_conf, 
        const int* __restrict__ species, 
        const int num_atoms, 
        const int num_species, 
        const int max_neighbours, 
        int* __restrict__ list, 
        int* __restrict__ count, 
        const float* __restrict__  cutoff_margin_sq, 
        Cell cell
    ) {
        if constexpr (use_graph) {
            if (!*flag) return;
        }

        int tid = blockDim.x * blockIdx.x + threadIdx.x;
        int warp_id = tid / 32;
        int lane_id = tid % 32;

        int i = warp_id;

        if (i < num_atoms) {

            float pxi, pyi, pzi;
            int si;

            if (lane_id == 0) {
                pxi = pos.x[i];
                pyi = pos.y[i];
                pzi = pos.z[i];
                si = species[i];
            }

            pxi = __shfl_sync(0xffffffff, pxi, 0);
            pyi = __shfl_sync(0xffffffff, pyi, 0);
            pzi = __shfl_sync(0xffffffff, pzi, 0);
            si = __shfl_sync(0xffffffff, si, 0);

            int c = 0;

            for (int j = 0; j < num_atoms; j += 32) {
                int j_curr = j + lane_id;
                bool is_neighbour = false;

                if (j_curr < num_atoms && i != j_curr) {
                    auto pxj = pos.x[j_curr];
                    auto pyj = pos.y[j_curr];
                    auto pzj = pos.z[j_curr];
                    int sj = species[j_curr];

                    // 距離の計算
                    auto dx = pxi - pxj;
                    auto dy = pyi - pyj;
                    auto dz = pzi - pzj;
                    
                    cell.apply_pbc_device(&dx, &dy, &dz);

                    const auto dist_sq = dx * dx + dy * dy + dz * dz;

                    if (dist_sq < cutoff_margin_sq[si * num_species + sj]) {
                        is_neighbour = true;
                    }
                }
            
                unsigned int mask = __ballot_sync(0xffffffff, is_neighbour);

                if (is_neighbour) {
                    int offset = __popc(mask & ((1u << lane_id) - 1));
                    int dst = c + offset;
                    if (dst < max_neighbours) {
                        list[i * max_neighbours + dst] = j_curr;
                    }
                }

                c += __popc(mask);
            }

            if (lane_id == 0) {
                count[i] = min(c, max_neighbours);
                nl_conf.x[i] = pxi;
                nl_conf.y[i] = pyi;
                nl_conf.z[i] = pzi;
            }
        }
    }

    template <bool use_graph>
    __global__ void generate_nl_cell_list_kernel(
        const bool* __restrict__ flag, 
        const DeviceVec3 pos, 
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
        const float* __restrict__ cutoff_margin_sq, 
        Cell cell
    ) { 
        if constexpr (use_graph) {
            if (!*flag) return;
        }

        cg::thread_block block = cg::this_thread_block();
        auto tile = cg::tiled_partition<TILE_SIZE>(block);

        const int lane_id = tile.thread_rank();
        const int tile_in_block = threadIdx.x / TILE_SIZE;
        const int tiles_per_block = blockDim.x / TILE_SIZE;

        int idx = blockIdx.x * tiles_per_block + tile_in_block;

        if (idx >= num_atoms) return;

        int cid, si;
        float pxi, pyi, pzi;

        if (lane_id == 0) {
            cid = cell_id[idx];
            pxi = pos.x[idx];
            pyi = pos.y[idx];
            pzi = pos.z[idx];
            si = species[idx];
        }

        cid = tile.shfl(cid, 0);
        pxi = tile.shfl(pxi, 0);
        pyi = tile.shfl(pyi, 0);
        pzi = tile.shfl(pzi, 0);
        si = tile.shfl(si, 0);

        int c = 0;

        // 粒子iのセルインデックス
        int cx = cid % Mx;
        int cy  = (cid / Mx) % My;
        int cz = cid / (Mx * My);

        for (int dz = -1; dz <= 1; dz ++) {
            // 粒子jのセルインデックス
            int jz = cz + dz;
            if (jz < 0)
                jz += Mz;
            else if (jz >= Mz)
                jz -= Mz;

            for (int dy = -1; dy <= 1; dy ++) {
                int jy = cy + dy;
                if (jy < 0)
                    jy += My;
                else if (jy >= My)
                    jy -= My;

                for (int dx = -1; dx <= 1; dx ++) {
                    int jx = cx + dx;
                    if (jx < 0)
                        jx += Mx;
                    else if (jx >= Mx)
                        jx -= Mx;
                    
                    // 粒子jが所属するセル
                    int jcell = jx + jy * Mx + jz * Mx * My;

                    int start_idx = 0;
                    int end_idx = 0;

                    if (lane_id == 0) {
                        start_idx = cell_start_idx[jcell];
                        end_idx = cell_start_idx[jcell + 1];
                    }

                    start_idx = tile.shfl(start_idx, 0);
                    end_idx = tile.shfl(end_idx, 0);

                    // TILE_SIZE毎のループ
                    for (int base = start_idx; base < end_idx; base += TILE_SIZE) {
                        const int j = base + lane_id;

                        bool is_neighbour = false;

                        if (j < end_idx && j != idx) {
                            const float pxj = pos.x[j];
                            const float pyj = pos.y[j];
                            const float pzj = pos.z[j];
                            const int sj = species[j];

                            float dx_pos = pxi - pxj;
                            float dy_pos = pyi - pyj;
                            float dz_pos = pzi - pzj;

                            cell.apply_pbc_device(&dx_pos, &dy_pos, &dz_pos);

                            const float dist_sq = dx_pos * dx_pos + dy_pos * dy_pos + dz_pos * dz_pos;

                            is_neighbour = dist_sq < cutoff_margin_sq[si * num_species + sj];
                        }

                        const unsigned mask = tile.ballot(is_neighbour);

                        const int n_found = __popc(mask);

                        if (is_neighbour) {
                            // tile内で自分より前のneighbour数を数えるマスク
                            const unsigned lower = (1u << lane_id) - 1u;
                            const int offset = __popc(mask & lower);
                            const int dst = c + offset;

                            if (dst < max_neighbours) {
                                list[idx * max_neighbours + dst] = j;
                            }
                        }

                        c += n_found;
                    }
                }
            }
        }

        if (lane_id == 0) {
            count[idx] = min(c, max_neighbours);
        }
    }

    template <bool use_graph>
    __global__ void update_nl_conf_kernel(
        const bool* __restrict__ flag, 
        const DeviceVec3 pos, 
        DeviceVec3 nl_conf, 
        int num_atoms
    ) {
        if constexpr (use_graph) {
            if (!*flag) return;
        }

        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if (idx < num_atoms) {
            nl_conf.x[idx] = pos.x[idx];
            nl_conf.y[idx] = pos.y[idx];
            nl_conf.z[idx] = pos.z[idx];
        }
    }

    __global__ void check_top2(
        Top2* top2, 
        bool* flag, 
        float margin_sq
    ) {
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            Top2 t = *top2;
            if (t.max1 + t.max2 + 2 * sqrtf(t.max1 * t.max2) > margin_sq) *flag = true;
        }
    }

    template <bool use_graph>
    __global__ void calc_cell_id_kernel(
        const bool* flag, 
        const DeviceVec3 pos, 
        int* __restrict__ cell_id, 
        int* __restrict__ perm, 
        const int num_atoms, 
        const int Mx, 
        const int My, 
        const int Mz, 
        Cell cell, 
        const float cell_size_inv_x, 
        const float cell_size_inv_y, 
        const float cell_size_inv_z
    ) {
        if constexpr (use_graph) {
            if (!*flag) return;
        }
        
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        if (idx >= num_atoms) return;

        auto px = pos.x[idx];
        auto py = pos.y[idx];
        auto pz = pos.z[idx];

        // pbc補正
        cell.apply_pbc_wrap_device(&px, &py, &pz);

        // セルインデックスの計算
        int cx = max(0, min(Mx - 1, (int)(px * cell_size_inv_x)));
        int cy = max(0, min(My - 1, (int)(py * cell_size_inv_y)));
        int cz = max(0, min(Mz - 1, (int)(pz * cell_size_inv_z)));
        int icell = cx + cy * Mx + cz * Mx * My;

        cell_id[idx] = icell;
        perm[idx] = idx;
    }

    __global__ void calc_cell_start_kernel(
        const bool* flag, 
        const int* sorted_cell_id,
        int* cell_start_idx,
        int N,
        int num_cells
    ) {
        if (!*flag) return;

        int cell = blockIdx.x * blockDim.x + threadIdx.x;

        if (cell > num_cells) return;

        // lower_bound(sorted_cell_id, cell)
        int lo = 0;
        int hi = N;

        while (lo < hi) {
            int mid = (lo + hi) / 2;

            if (sorted_cell_id[mid] < cell)
                lo = mid + 1;
            else
                hi = mid;
        }

        cell_start_idx[cell] = lo;
    }

    template __global__ void generate_nl_kernel<false>(bool*, const DeviceVec3, const DeviceVec3, const int*, const int, const int, const int, int*, int*, const float*, Cell);
    template __global__ void generate_nl_kernel<true>(bool*, const DeviceVec3, const DeviceVec3, const int*, const int, const int, const int, int*, int*, const float*, Cell);
    template __global__ void generate_nl_cell_list_kernel<false>(const bool*, const DeviceVec3, const int*, const int, const int, const int, const int, const int, const int, int*, int*, const int*, const int*, const float*, Cell);
    template __global__ void generate_nl_cell_list_kernel<true>(const bool*, const DeviceVec3, const int*, const int, const int, const int, const int, const int, const int, int*, int*, const int*, const int*, const float*, Cell);
    template __global__ void update_nl_conf_kernel<false>(const bool*, const DeviceVec3, DeviceVec3, int);
    template __global__ void update_nl_conf_kernel<true>(const bool*, const DeviceVec3, DeviceVec3, int);
    template __global__ void calc_cell_id_kernel<false>(const bool*, const DeviceVec3, int*, int*, const int, const int, const int, const int, Cell, const float, const float, const float);
    template __global__ void calc_cell_id_kernel<true>(const bool*, const DeviceVec3, int*, int*, const int, const int, const int, const int, Cell, const float, const float, const float);
}
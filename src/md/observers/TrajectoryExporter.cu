#include <md/observers/TrajectoryExporter.hpp>

#include <md/core/State.hpp>
#include <md/interactions/Interaction.hpp>

#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <stdexcept>

namespace md::observers {
    TrajectoryExporter::TrajectoryExporter(
        State* state, 
        Interaction* interaction, 
        const std::string& output_path,
        const std::vector<std::string>& species_to_symbol
    ) : output_(output_path), interaction_(interaction), species_to_symbol_(species_to_symbol) {
        if (!output_) {
            throw std::runtime_error("TrajectoryExporter: could not open output file: " + output_path);
        }

        const auto N = static_cast<std::size_t>(state->n_atoms_);
        positions_.resize(3 * N);
        forces_.resize(3 * N);
        images_.resize(3 * N);
        species_.resize(N);
        particle_ids_.resize(N);
    }

    void TrajectoryExporter::export_frame(State* state, SimState& simstate, bool unwrap) {
        const auto N = static_cast<std::size_t>(state->n_atoms_);

        CUDA_CHECK(cudaMemcpy(positions_.data(), state->particle_.pos.x, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(positions_.data() + N, state->particle_.pos.y, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(positions_.data() + 2 * N, state->particle_.pos.z, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(forces_.data(), state->particle_.force.x, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(forces_.data() + N, state->particle_.force.y, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(forces_.data() + 2 * N, state->particle_.force.z, N * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(species_.data(), state->particle_.species, N * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(particle_ids_.data(), state->particle_.particle_id, N * sizeof(int), cudaMemcpyDeviceToHost));
        if (unwrap) {
            CUDA_CHECK(cudaMemcpy(images_.data(), state->particle_.image.x, N * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(images_.data() + N, state->particle_.image.y, N * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(images_.data() + 2 * N, state->particle_.image.z, N * sizeof(int), cudaMemcpyDeviceToHost));
        }

        std::vector<int> current_index_by_id(N, -1);
        for (int i = 0; i < N; i ++) {
            const int id = particle_ids_[i];
            current_index_by_id[id] = i;
        }

        std::vector<float> h_lattice(3);
        CUDA_CHECK(cudaMemcpy(h_lattice.data(), state->cell_.lattice, 3 * sizeof(float), cudaMemcpyDeviceToHost));
        const float potential = interaction_->calc_potential(state, simstate);
        output_ << std::scientific << std::setprecision(7);
        output_ << N << '\n';
        output_ << "Lattice=\"" << h_lattice[0] << " 0.0 0.0 0.0 "
                << h_lattice[1] << " 0.0 0.0 0.0 " << h_lattice[2]
                << "\" Properties=species:S:1:pos:R:3:forces:R:3 energy=" << potential << " pbc=\"T T T\"\n";

        for (std::size_t id = 0; id < N; ++id) {
            const auto current = (std::size_t)current_index_by_id[id];
            const float x = positions_[current] + (unwrap ? images_[current] * h_lattice[0] : 0.0f);
            const float y = positions_[N + current] + (unwrap ? images_[N + current] * h_lattice[1] : 0.0f);
            const float z = positions_[2 * N + current] + (unwrap ? images_[2 * N + current] * h_lattice[2] : 0.0f);
            output_ << species_to_symbol_[species_[current]] << ' '
                    << x << ' ' << y << ' ' << z << ' '
                    << forces_[current] << ' ' << forces_[N + current] << ' ' << forces_[2 * N + current] << '\n';
        }
        output_.flush();
        if (!output_) {
            throw std::runtime_error("TrajectoryExporter: failed while writing trajectory");
        }
    }
}

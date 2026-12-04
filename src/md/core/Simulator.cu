#include <md/core/Simulator.hpp>

#include <md/core/State.hpp>
#include <md/integrators/Integrator.hpp>
#include <md/interactions/Interaction.hpp>
#include <md/observers/Observer.hpp>

#include <chrono>
#include <iostream>

using namespace md;

void Simulator::run(float tsim, bool use_graph, int log_step)  {
    const int start_step = simstate.current_steps;

    // シミュレーション開始時間
    auto start = std::chrono::steady_clock::now();

    StepFlags flag = {false, true, true};

    if (simstate.current_steps == 0) {
        interaction->calc_force(state, simstate, flag);
    }

    int total_steps = static_cast<int>(tsim / simstate.dt);
    total_steps += simstate.current_steps;

    int next_print_step = ((simstate.current_steps / log_step) + 1) * log_step;

    // メインループ
    while (simstate.current_steps < total_steps) {  
        // フラグの取得
        StepFlags f1 = integrator->getStepFlags(simstate);
        StepFlags f2 = observer->getStepFlags(simstate);
        flag = f1 | f2;

        if (use_graph) {
            throw std::runtime_error("CUDA Graphs使用時の動作は未実装です。");

        } else {
            integrator->integrateStepOne(state, simstate, flag);
            state->apply_pbc(simstate.stream);
            interaction->calc_force(state, simstate, flag);
            integrator->integrateStepTwo(state, simstate);
        }

        observer->output(state, simstate);
        simstate.current_steps ++;

        if (simstate.current_steps >= next_print_step) {
            cudaStreamSynchronize(simstate.stream);

            auto current_time = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(current_time - start).count();

            int completed_steps = simstate.current_steps - start_step;
            int remaining_steps = total_steps - simstate.current_steps;

            double estimated_remaining_s = elapsed_s * (double)remaining_steps / (double)completed_steps;

            std::cout << "Current steps: " << simstate.current_steps << " / " << total_steps << ", " << "経過時間：" << elapsed_s << "s" << ", " << "残り時間（予測）" << estimated_remaining_s << "s" << std::endl;

            next_print_step = ((simstate.current_steps / log_step) + 1) * log_step;
        }
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(end - start).count();

    std::cout << "かかった時間：" << elapsed_s << "s" << std::endl;
}
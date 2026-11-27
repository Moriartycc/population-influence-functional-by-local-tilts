// Exact maxima over one or two intervals with an integer empirical mass budget.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

class EmpiricalIntervals {
    struct Row {
        std::vector<double> end_one, best_one, end_two, best_two;
        explicit Row(int n) : end_one(n+1), best_one(n+1), end_two(n+1), best_two(n+1) {}
    };
    Row first, second;
public:
    explicit EmpiricalIntervals(int n) : first(n), second(n) {}

    template<class Budgets>
    std::vector<std::array<double,2>> maxima(const std::vector<double>& y,
            const std::vector<int>& count, const Budgets& budgets, bool fixed_original) {
        const int n = static_cast<int>(y.size());
        const double mean = std::inner_product(y.begin(), y.end(), count.begin(), 0.0)/n;
        const int limit = static_cast<int>(std::floor(n*budgets.back().gamma + 1e-10));
        Row* prev = &first;
        Row* next = &second;
        prev->end_one[0]=prev->best_one[0]=prev->end_two[0]=prev->best_two[0]=0.;
        int used = 0;
        bool in_middle = false;
        for (int i=0; i<n; ++i) {
            const int mass = fixed_original ? 1 : count[i];
            if (!mass) continue;
            // All negative scores form a central region. A union containing that
            // whole region has nonpositive total score since the scores sum to zero.
            if (y[i] < mean) {
                if (!in_middle) {
                    std::fill_n(prev->end_one.begin(), used+1, 0.);
                    std::fill_n(prev->end_two.begin(), used+1, 0.);
                    in_middle = true;
                }
                continue;
            }
            const double score = count[i]*(y[i]-mean);
            const int stop = std::min(limit, used+mass);
            for (int c=0; c<mass && c<=stop; ++c) {
                next->end_one[c] = next->end_two[c] = 0.;
                next->best_one[c] = prev->best_one[std::min(used,c)];
                next->best_two[c] = prev->best_two[std::min(used,c)];
            }
            // end counts solutions that take this whole group. best also allows
            // skipping it. Capacities above used share the old unconstrained best.
            for (int c=mass; c<=used; ++c) {
                next->end_one[c] = prev->end_one[c-mass]+score;
                next->end_two[c] = std::max(prev->best_one[c-mass],prev->end_two[c-mass])+score;
                next->best_one[c] = std::max(prev->best_one[c],next->end_one[c]);
                next->best_two[c] = std::max(prev->best_two[c],next->end_two[c]);
            }
            for (int c=std::max(mass,used+1); c<=stop; ++c) {
                next->end_one[c] = prev->end_one[c-mass]+score;
                next->end_two[c] = std::max(prev->best_one[c-mass],prev->end_two[c-mass])+score;
                next->best_one[c] = std::max(prev->best_one[used],next->end_one[c]);
                next->best_two[c] = std::max(prev->best_two[used],next->end_two[c]);
            }
            used=stop;
            std::swap(prev,next);
        }
        std::vector<std::array<double,2>> result;
        for (const auto& b : budgets) {
            const int cap = std::min(used, int(std::floor(n*b.gamma+1e-10)));
            result.push_back({prev->best_one[cap]/n,prev->best_two[cap]/n});
        }
        return result;
    }
};

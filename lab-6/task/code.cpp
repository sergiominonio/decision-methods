#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <cassert>
#include <clocale>

struct AnchorSpec {
    double min_anchor;
    double max_anchor;
    bool is_max_better;
};

struct AggregatedRow {
    int index;
    std::string name;
    bool admitted;
    std::string reject_reason;
    std::vector<double> z;
    std::vector<double> contributions;
    double total_score;
};

// Перевірка коректності вхідних даних та якорів (R1, R4)
void validateAnchoredInput(const std::vector<std::vector<int>>& matrix,
    const std::vector<AnchorSpec>& anchors,
    const std::vector<double>& weight_points) {
    if (matrix.empty() || anchors.empty() || weight_points.empty()) {
        throw std::invalid_argument("Помилка: вхідні дані, якорі або ваги порожні.");
    }
    size_t cols = anchors.size();
    if (weight_points.size() != cols) {
        throw std::invalid_argument("Помилка: кількість ваг не збігається з кількістю критеріїв.");
    }
    double sum_w = 0.0;
    for (size_t j = 0; j < cols; ++j) {
        if (anchors[j].max_anchor <= anchors[j].min_anchor) {
            throw std::invalid_argument("Помилка: некоректні межі якоря (max <= min).");
        }
        if (weight_points[j] < 0.0) {
            throw std::invalid_argument("Помилка: вага не може бути від'ємною.");
        }
        sum_w += weight_points[j];
    }
    if (sum_w <= 1e-12) {
        throw std::invalid_argument("Помилка: сума ваг має бути додатною.");
    }
    for (size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != cols) {
            throw std::invalid_argument("Помилка: некоректна розмірність рядка " + std::to_string(i));
        }
        for (size_t j = 0; j < cols; ++j) {
            if (matrix[i][j] < 0) {
                throw std::invalid_argument("Помилка: від'ємне значення у матриці.");
            }
            if (j == 1 && matrix[i][j] > 100) {
                throw std::invalid_argument("Помилка: якість перевищує 100%.");
            }
        }
    }
}

// Етап 1 (допуск) + Етап 2 (нормування за якорями) + Етап 3 (агрегація) (R2, R3)
std::vector<AggregatedRow> runAnchoredPipeline(
    const std::vector<std::string>& names,
    const std::vector<std::vector<int>>& matrix,
    int max_cost,
    int min_quality,
    int max_time,
    const std::vector<AnchorSpec>& anchors,
    const std::vector<double>& weight_points) {

    validateAnchoredInput(matrix, anchors, weight_points);
    size_t n_cols = anchors.size();
    double sum_w = std::accumulate(weight_points.begin(), weight_points.end(), 0.0);

    std::vector<double> weights(n_cols);
    for (size_t j = 0; j < n_cols; ++j) {
        weights[j] = weight_points[j] / sum_w;
    }

    std::vector<AggregatedRow> results;
    for (size_t i = 0; i < matrix.size(); ++i) {
        AggregatedRow row;
        row.index = static_cast<int>(i);
        row.name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        row.admitted = true;
        row.total_score = 0.0;

        // Перевірка умов допуску (R2)
        if (matrix[i][0] > max_cost) {
            row.admitted = false;
            row.reject_reason += "вартість " + std::to_string(matrix[i][0]) + " > " + std::to_string(max_cost) + "; ";
        }
        if (matrix[i][1] < min_quality) {
            row.admitted = false;
            row.reject_reason += "якість " + std::to_string(matrix[i][1]) + " < " + std::to_string(min_quality) + "; ";
        }
        if (matrix[i][2] > max_time) {
            row.admitted = false;
            row.reject_reason += "час " + std::to_string(matrix[i][2]) + " > " + std::to_string(max_time) + "; ";
        }

        if (row.admitted) {
            for (size_t j = 0; j < n_cols; ++j) {
                double span = anchors[j].max_anchor - anchors[j].min_anchor;
                double raw_z = anchors[j].is_max_better
                    ? (matrix[i][j] - anchors[j].min_anchor) / span
                    : (anchors[j].max_anchor - matrix[i][j]) / span;
                double z_clamped = std::max(0.0, std::min(1.0, raw_z));
                double contrib = weights[j] * z_clamped;

                row.z.push_back(z_clamped);
                row.contributions.push_back(contrib);
                row.total_score += contrib;
            }
        }
        results.push_back(row);
    }
    return results;
}

std::vector<int> getAdmittedLeaders(const std::vector<AggregatedRow>& rows, double eps = 1e-9) {
    double best = -1.0;
    for (const auto& r : rows) {
        if (r.admitted) {
            best = std::max(best, r.total_score);
        }
    }
    std::vector<int> leaders;
    if (best < 0.0) return leaders;
    for (const auto& r : rows) {
        if (r.admitted && std::abs(r.total_score - best) <= eps) {
            leaders.push_back(r.index);
        }
    }
    return leaders;
}

void printPipelineReport(const std::string& title, const std::vector<AggregatedRow>& rows) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== " << title << " ===\n";
    for (const auto& r : rows) {
        std::cout << "[" << r.index << "] " << std::left << std::setw(12) << r.name;
        if (!r.admitted) {
            std::cout << " | ВІДСІЯНО (" << r.reject_reason << ")\n";
        }
        else {
            std::cout << " | ДОПУЩЕНО | Внески: [";
            for (size_t j = 0; j < r.contributions.size(); ++j) {
                std::cout << r.contributions[j] << (j + 1 < r.contributions.size() ? ", " : "");
            }
            std::cout << "] | Підсумок S = " << r.total_score << "\n";
        }
    }
    auto leaders = getAdmittedLeaders(rows);
    std::cout << "Контрольний вихід (лідер): [";
    for (size_t i = 0; i < leaders.size(); ++i) {
        std::cout << leaders[i] << (i + 1 < leaders.size() ? ", " : "");
    }
    std::cout << "]\n\n";
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Вхідні дані Варіанта 12 та параметри [33, 80, 4, 4, 2, 21]
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<int>> matrix = {
        {18, 69, 7},
        {45, 95, 16},
        {27, 86, 11},
        {31, 91, 13}
    };
    int max_cost = 33, min_quality = 80, max_time = 21;
    std::vector<AnchorSpec> anchors = {
        {0.0, 33.0, false},  // x0: min, якір [0, 33]
        {80.0, 100.0, true}, // x1: max, якір [80, 100]
        {0.0, 21.0, false}   // x2: min, якір [0, 21]
    };
    std::vector<double> weight_points = { 4.0, 4.0, 2.0 };

    auto base_res = runAnchoredPipeline(names, matrix, max_cost, min_quality, max_time, anchors, weight_points);
    printPipelineReport("Базовий розрахунок (Варіант 12)", base_res);

    // Перевірка контрольного виходу [3] та ручної звірки
    assert((getAdmittedLeaders(base_res) == std::vector<int>{3}));
    assert(std::abs(base_res[2].total_score - 0.287965) < 1e-4);
    assert(std::abs(base_res[3].total_score - 0.320433) < 1e-4);

    // 2. Експеримент R5: модифікація виміру вартості (+2 та +3 ум. од. через повторну розмітку)
    auto matrix_plus2 = matrix;
    auto matrix_plus3 = matrix;
    for (size_t i = 0; i < matrix.size(); ++i) {
        matrix_plus2[i][0] += 2;
        matrix_plus3[i][0] += 3;
    }

    auto exp_plus2 = runAnchoredPipeline(names, matrix_plus2, max_cost, min_quality, max_time, anchors, weight_points);
    printPipelineReport("Експеримент R5 (вартість +2 ум. од. — допуск і лідер не змінилися)", exp_plus2);
    assert((getAdmittedLeaders(exp_plus2) == std::vector<int>{3}));

    auto exp_plus3 = runAnchoredPipeline(names, matrix_plus3, max_cost, min_quality, max_time, anchors, weight_points);
    printPipelineReport("Експеримент R5 (вартість +3 ум. од. — змінився допуск і лідер)", exp_plus3);
    assert((getAdmittedLeaders(exp_plus3) == std::vector<int>{2}));

    // 3. Граничний та помилковий тести (R4)
    auto boundary_res = runAnchoredPipeline({ "Межа" }, { {33, 80, 21} }, max_cost, min_quality, max_time, anchors, weight_points);
    assert(boundary_res[0].admitted && std::abs(boundary_res[0].total_score - 0.0) < 1e-9);
    std::cout << "Тест граничного входу [33, 80, 21] пройдено (допущено, S = 0.000).\n";

    try {
        runAnchoredPipeline(names, { {-5, 85, 10} }, max_cost, min_quality, max_time, anchors, weight_points);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу пройдено: " << ex.what() << "\n";
    }

    return 0;
}

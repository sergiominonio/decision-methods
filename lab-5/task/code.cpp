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

struct SwingResult {
    int index;
    std::string name;
    std::vector<double> z;
    std::vector<double> contributions;
    double total_score;
};

// Перевірка коректності вхідної матриці та балів swing-порівняння (R1, R4)
void validateSwingInput(const std::vector<std::vector<int>>& matrix,
    const std::vector<double>& swing_points,
    const std::vector<bool>& is_max_better) {
    if (matrix.empty() || swing_points.empty()) {
        throw std::invalid_argument("Помилка: матриця або вектор параметрів порожні.");
    }
    size_t cols = is_max_better.size();
    if (swing_points.size() != cols) {
        throw std::invalid_argument("Помилка: кількість параметрів не збігається з кількістю критеріїв.");
    }
    double sum_points = 0.0;
    for (double p : swing_points) {
        if (p < 0.0) {
            throw std::invalid_argument("Помилка: бал swing-порівняння не може бути від'ємним.");
        }
        sum_points += p;
    }
    if (sum_points <= 1e-12) {
        throw std::invalid_argument("Помилка: сума балів ваг повинна бути додатною.");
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
                throw std::invalid_argument("Помилка: значення якості перевищує 100%.");
            }
        }
    }
}

// Розрахунок ваг, нормованих оцінок та внесків (R2, R3)
std::vector<SwingResult> evaluateSwing(
    const std::vector<std::string>& names,
    const std::vector<std::vector<int>>& matrix,
    const std::vector<double>& swing_points,
    const std::vector<bool>& is_max_better) {

    validateSwingInput(matrix, swing_points, is_max_better);
    size_t n_rows = matrix.size();
    size_t n_cols = is_max_better.size();

    double total_points = std::accumulate(swing_points.begin(), swing_points.end(), 0.0);
    std::vector<double> weights(n_cols);
    for (size_t j = 0; j < n_cols; ++j) {
        weights[j] = swing_points[j] / total_points;
    }

    std::vector<int> c_min(n_cols), c_max(n_cols);
    for (size_t j = 0; j < n_cols; ++j) {
        c_min[j] = matrix[0][j];
        c_max[j] = matrix[0][j];
        for (size_t i = 1; i < n_rows; ++i) {
            c_min[j] = std::min(c_min[j], matrix[i][j]);
            c_max[j] = std::max(c_max[j], matrix[i][j]);
        }
    }

    std::vector<SwingResult> results;
    for (size_t i = 0; i < n_rows; ++i) {
        SwingResult res;
        res.index = static_cast<int>(i);
        res.name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        res.total_score = 0.0;

        for (size_t j = 0; j < n_cols; ++j) {
            double z_val = 0.0;
            if (c_max[j] != c_min[j]) {
                double span = static_cast<double>(c_max[j] - c_min[j]);
                z_val = is_max_better[j]
                    ? (matrix[i][j] - c_min[j]) / span
                    : (c_max[j] - matrix[i][j]) / span;
            }
            double contrib = weights[j] * z_val;
            res.z.push_back(z_val);
            res.contributions.push_back(contrib);
            res.total_score += contrib;
        }
        results.push_back(res);
    }
    return results;
}

// Збереження множини максимумів з урахуванням машинної похибки (R3, R4)
std::vector<int> getMaxSet(const std::vector<SwingResult>& results, double eps = 1e-9) {
    double best = -1.0;
    for (const auto& r : results) {
        best = std::max(best, r.total_score);
    }
    std::vector<int> winners;
    for (const auto& r : results) {
        if (std::abs(r.total_score - best) <= eps) {
            winners.push_back(r.index);
        }
    }
    return winners;
}

void printSwingReport(const std::string& title, const std::vector<SwingResult>& results) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== " << title << " ===\n";
    for (const auto& r : results) {
        std::cout << "[" << r.index << "] " << std::left << std::setw(12) << r.name
            << " | Внески: [";
        for (size_t j = 0; j < r.contributions.size(); ++j) {
            std::cout << r.contributions[j] << (j + 1 < r.contributions.size() ? ", " : "");
        }
        std::cout << "] | Підсумок = " << r.total_score << "\n";
    }
    auto winners = getMaxSet(results);
    std::cout << "Множина максимумів: [";
    for (size_t i = 0; i < winners.size(); ++i) {
        std::cout << winners[i] << (i + 1 < winners.size() ? ", " : "");
    }
    std::cout << "]\n\n";
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Вхідні дані Варіанта 12 та swing-бали [2, 7, 1]
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<int>> matrix = {
        {18, 69, 7},
        {45, 95, 16},
        {27, 86, 11},
        {31, 91, 13}
    };
    std::vector<double> base_points = { 2.0, 7.0, 1.0 };
    std::vector<bool> directions = { false, true, false }; // min, max, min

    auto base_res = evaluateSwing(names, matrix, base_points, directions);
    printSwingReport("Базовий swing-розрахунок (бали [2, 7, 1])", base_res);

    // Перевірка контрольного виходу [3] та ручної звірки рядка 3
    assert((getMaxSet(base_res) == std::vector<int>{3}));
    assert(std::abs(base_res[3].total_score - 0.729345) < 1e-4);

    // 2. Обов'язковий експеримент (R5): зміна балів на [2, 6, 2] та перевірка інтервалу стійкості
    auto exp_res = evaluateSwing(names, matrix, { 2.0, 6.0, 2.0 }, directions);
    printSwingReport("Експеримент R5 (повторна розмітка, бали [2, 6, 2])", exp_res);
    assert((getMaxSet(exp_res) == std::vector<int>{3}));

    // Перевірка меж інтервалу стійкості w1 у (0.473, 0.748)
    auto low_in = evaluateSwing(names, matrix, { (2.0 / 3.0) * 0.52, 0.48, (1.0 / 3.0) * 0.52 }, directions);
    auto low_out = evaluateSwing(names, matrix, { (2.0 / 3.0) * 0.53, 0.47, (1.0 / 3.0) * 0.53 }, directions);
    auto high_in = evaluateSwing(names, matrix, { (2.0 / 3.0) * 0.26, 0.74, (1.0 / 3.0) * 0.26 }, directions);
    auto high_out = evaluateSwing(names, matrix, { (2.0 / 3.0) * 0.25, 0.75, (1.0 / 3.0) * 0.25 }, directions);

    assert((getMaxSet(low_in) == std::vector<int>{3}));
    assert((getMaxSet(low_out) == std::vector<int>{2}));
    assert((getMaxSet(high_in) == std::vector<int>{3}));
    assert((getMaxSet(high_out) == std::vector<int>{1}));
    std::cout << "Тест інтервалу стійкості лідера [3] при w1 у (0.474, 0.748) пройдено.\n\n";

    // 3. Граничний тест (нічия) та помилковий вхід (R4)
    auto tie_res = evaluateSwing({ "A", "B" }, { {10, 80, 10}, {20, 90, 5} }, { 1.0, 1.0, 1.0 }, directions);
    assert((getMaxSet(tie_res) == std::vector<int>{0, 1}));
    std::cout << "Тест граничного випадку (нічия [0, 1]) пройдено.\n";

    try {
        evaluateSwing(names, matrix, { 0.0, 0.0, 0.0 }, directions);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу пройдено: " << ex.what() << "\n";
    }

    return 0;
}

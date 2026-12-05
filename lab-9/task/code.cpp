#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cassert>
#include <clocale>

constexpr double EPS = 1e-9;

struct Interval {
    double low;
    double high;
};

struct ParetoResult {
    std::vector<std::vector<int>> dominance_matrix;
    std::vector<int> dominator_counts;
    std::vector<int> pareto_front;
};

// R1. Перевірка коректності точкової матриці рішень та параметрів
void validatePointInput(const std::vector<std::vector<double>>& matrix,
    const std::vector<double>& parameters,
    const std::vector<bool>& is_max_better) {
    if (!parameters.empty()) {
        throw std::invalid_argument("Помилка R1: для пошуку фронту Парето вектор параметрів має бути порожнім [].");
    }
    if (matrix.empty() || is_max_better.empty()) {
        throw std::invalid_argument("Помилка R1: матриця рішень або перелік критеріїв порожні.");
    }
    std::size_t cols = is_max_better.size();
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != cols) {
            throw std::invalid_argument("Помилка R1: некоректна кількість стовпців у рядку " + std::to_string(i));
        }
        if (matrix[i][0] < 0.0 || matrix[i][2] < 0.0) {
            throw std::invalid_argument("Помилка R1: вартість і час не можуть бути від'ємними.");
        }
        if (matrix[i][1] < 0.0 || matrix[i][1] > 100.0) {
            throw std::invalid_argument("Помилка R1: якість розмітки має бути в межах [0, 100] %.");
        }
    }
}

// Перевірка точкового домінування: чи домінує рядок A над рядком B
bool dominatesPoint(const std::vector<double>& a,
    const std::vector<double>& b,
    const std::vector<bool>& is_max_better) {
    bool strictly_better_in_one = false;
    for (std::size_t j = 0; j < is_max_better.size(); ++j) {
        if (is_max_better[j]) {
            if (a[j] < b[j] - EPS) {
                return false;
            }
            if (a[j] > b[j] + EPS) {
                strictly_better_in_one = true;
            }
        }
        else {
            if (a[j] > b[j] + EPS) {
                return false;
            }
            if (a[j] < b[j] - EPS) {
                strictly_better_in_one = true;
            }
        }
    }
    return strictly_better_in_one;
}

// R2–R3. Побудова матриці домінування та точкового фронту Парето
ParetoResult solvePointPareto(const std::vector<std::vector<double>>& matrix,
    const std::vector<double>& parameters,
    const std::vector<bool>& is_max_better) {
    validatePointInput(matrix, parameters, is_max_better);

    std::size_t n = matrix.size();
    ParetoResult res;
    res.dominance_matrix.assign(n, std::vector<int>(n, 0));
    res.dominator_counts.assign(n, 0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && dominatesPoint(matrix[i], matrix[j], is_max_better)) {
                res.dominance_matrix[i][j] = 1;
                res.dominator_counts[j] += 1;
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (res.dominator_counts[i] == 0) {
            res.pareto_front.push_back(static_cast<int>(i));
        }
    }
    return res;
}

// R3, R5. Суворе інтервальне домінування: найгірший випадок A не гірший за найкращий випадок B
bool dominatesIntervalStrict(const std::vector<Interval>& a,
    const std::vector<Interval>& b,
    const std::vector<bool>& is_max_better) {
    bool strictly_better_in_one = false;
    for (std::size_t j = 0; j < is_max_better.size(); ++j) {
        if (is_max_better[j]) {
            if (a[j].low < b[j].high - EPS) {
                return false;
            }
            if (a[j].low > b[j].high + EPS) {
                strictly_better_in_one = true;
            }
        }
        else {
            if (a[j].high > b[j].low + EPS) {
                return false;
            }
            if (a[j].high < b[j].low - EPS) {
                strictly_better_in_one = true;
            }
        }
    }
    return strictly_better_in_one;
}

ParetoResult solveIntervalPareto(const std::vector<std::vector<Interval>>& interval_matrix,
    const std::vector<bool>& is_max_better) {
    if (interval_matrix.empty() || is_max_better.empty()) {
        throw std::invalid_argument("Помилка R1: інтервальна матриця порожня.");
    }
    std::size_t n = interval_matrix.size();
    std::size_t cols = is_max_better.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (interval_matrix[i].size() != cols) {
            throw std::invalid_argument("Помилка R1: некоректна розмірність інтервального рядка.");
        }
        for (std::size_t j = 0; j < cols; ++j) {
            if (interval_matrix[i][j].low > interval_matrix[i][j].high + EPS) {
                throw std::invalid_argument("Помилка R1: нижня межа інтервалу перевищує верхню.");
            }
        }
    }

    ParetoResult res;
    res.dominance_matrix.assign(n, std::vector<int>(n, 0));
    res.dominator_counts.assign(n, 0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && dominatesIntervalStrict(interval_matrix[i], interval_matrix[j], is_max_better)) {
                res.dominance_matrix[i][j] = 1;
                res.dominator_counts[j] += 1;
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (res.dominator_counts[i] == 0) {
            res.pareto_front.push_back(static_cast<int>(i));
        }
    }
    return res;
}

void printParetoReport(const std::string& title,
    const std::vector<std::string>& names,
    const ParetoResult& res) {
    std::cout << "=== " << title << " ===\n";
    std::cout << "Матриця домінування (4x4):\n";
    for (std::size_t i = 0; i < res.dominance_matrix.size(); ++i) {
        std::cout << "  [" << i << "] " << std::left << std::setw(11) << names[i] << ": [";
        for (std::size_t j = 0; j < res.dominance_matrix[i].size(); ++j) {
            std::cout << res.dominance_matrix[i][j] << (j + 1 < res.dominance_matrix[i].size() ? ", " : "");
        }
        std::cout << "] (домінаторів: " << res.dominator_counts[i] << ")\n";
    }

    std::cout << "Контрольний вихід (недоміновані варіанти): [";
    for (std::size_t i = 0; i < res.pareto_front.size(); ++i) {
        std::cout << res.pareto_front[i] << (i + 1 < res.pareto_front.size() ? ", " : "");
    }
    std::cout << "]\n\n";
}

void runTests() {
    std::vector<std::vector<double>> matrix = {
        {18.0, 69.0, 7.0},
        {45.0, 95.0, 16.0},
        {27.0, 86.0, 11.0},
        {31.0, 91.0, 13.0}
    };
    std::vector<double> empty_params = {};
    std::vector<bool> directions = { false, true, false }; // min, max, min

    // Тест R1–R2: базовий точковий фронт [0, 1, 2, 3] та нульова матриця домінування
    auto base_res = solvePointPareto(matrix, empty_params, directions);
    assert((base_res.pareto_front == std::vector<int>{0, 1, 2, 3}));
    for (const auto& row : base_res.dominance_matrix) {
        for (int val : row) {
            assert(val == 0);
        }
    }

    // Тест R3–R5: інтервальна перевірка з перетином інтервалів (суворого домінування немає -> [0, 1, 2, 3])
    std::vector<std::vector<Interval>> overlap_intervals = {
        {{18.0, 28.0}, {65.0, 69.0}, {7.0, 12.0}},
        {{44.0, 46.0}, {94.0, 96.0}, {15.0, 16.0}},
        {{26.0, 28.0}, {85.0, 87.0}, {10.0, 11.0}},
        {{30.0, 32.0}, {90.0, 92.0}, {12.0, 13.0}}
    };
    auto overlap_res = solveIntervalPareto(overlap_intervals, directions);
    assert((overlap_res.pareto_front == std::vector<int>{0, 1, 2, 3}));

    // Тест R5: зсув інтервалу повторної розмітки для 0 -> варіант 2 строго домінує над 0, фронт [1, 2, 3]
    std::vector<std::vector<Interval>> shifted_intervals = overlap_intervals;
    shifted_intervals[0] = { {28.0, 32.0}, {65.0, 68.0}, {12.0, 14.0} };
    auto shifted_res = solveIntervalPareto(shifted_intervals, directions);
    assert(shifted_res.dominance_matrix[2][0] == 1);
    assert((shifted_res.pareto_front == std::vector<int>{1, 2, 3}));

    // Тест R4: граничний випадок (рівність витрат і часу [27, 69, 11] проти [27, 86, 11] -> 2 домінує над 0)
    auto border_matrix = matrix;
    border_matrix[0] = { 27.0, 69.0, 11.0 };
    auto border_res = solvePointPareto(border_matrix, empty_params, directions);
    assert(border_res.dominance_matrix[2][0] == 1);
    assert((border_res.pareto_front == std::vector<int>{1, 2, 3}));

    // Тест R4: помилкові вхідні дані (якість > 100%, непорожні параметри, L > U)
    bool caught_quality = false;
    try {
        solvePointPareto({ {18.0, 105.0, 7.0} }, empty_params, directions);
    }
    catch (const std::invalid_argument&) {
        caught_quality = true;
    }
    assert(caught_quality);

    bool caught_interval = false;
    try {
        solveIntervalPareto({ {{30.0, 20.0}, {65.0, 69.0}, {7.0, 12.0}} }, directions);
    }
    catch (const std::invalid_argument&) {
        caught_interval = true;
    }
    assert(caught_interval);
}

int main() {
    setlocale(LC_ALL, "");

    runTests();

    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<double>> matrix = {
        {18.0, 69.0, 7.0},
        {45.0, 95.0, 16.0},
        {27.0, 86.0, 11.0},
        {31.0, 91.0, 13.0}
    };
    std::vector<bool> directions = { false, true, false };

    // 1. Базовий точковий розрахунок фронту Парето
    auto base_res = solvePointPareto(matrix, {}, directions);
    printParetoReport("Базовий точковий фронт Парето (Варіант 12)", names, base_res);

    // 2. Експеримент R5: інтервальний фронт при зсуві повторної розмітки для Волонтерів
    std::vector<std::vector<Interval>> exp_intervals = {
        {{28.0, 32.0}, {65.0, 68.0}, {12.0, 14.0}},
        {{44.0, 46.0}, {94.0, 96.0}, {15.0, 16.0}},
        {{26.0, 28.0}, {85.0, 87.0}, {10.0, 11.0}},
        {{30.0, 32.0}, {90.0, 92.0}, {12.0, 13.0}}
    };
    auto exp_res = solveIntervalPareto(exp_intervals, directions);
    printParetoReport("Експеримент R5 (інтервальний фронт після повторної розмітки)", names, exp_res);

    return 0;
}

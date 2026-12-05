#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <cassert>
#include <clocale>

constexpr double EPS = 1e-9;

struct TopsisRow {
    int index;
    std::string name;
    std::vector<double> weighted_norm;
    double dist_ideal;
    double dist_anti_ideal;
    double closeness;
};

struct TopsisResult {
    std::vector<double> column_norms;
    std::vector<double> weights;
    std::vector<double> ideal;
    std::vector<double> anti_ideal;
    std::vector<TopsisRow> rows;
    std::vector<int> winners;
    double runner_up_gap;
};

// R1. Перевірка коректності матриці рішень, вагових балів і напрямів критеріїв
void validateTopsisInput(const std::vector<std::vector<double>>& matrix,
    const std::vector<double>& weight_points,
    const std::vector<bool>& is_max_better) {
    if (matrix.empty() || weight_points.empty()) {
        throw std::invalid_argument("Помилка R1: матриця або вектор параметрів порожні.");
    }
    std::size_t cols = is_max_better.size();
    if (weight_points.size() != cols) {
        throw std::invalid_argument("Помилка R1: кількість параметрів не збігається з кількістю критеріїв.");
    }

    double sum_weights = 0.0;
    for (double w : weight_points) {
        if (w < 0.0) {
            throw std::invalid_argument("Помилка R1: ваговий бал не може бути від'ємним.");
        }
        sum_weights += w;
    }
    if (sum_weights <= EPS) {
        throw std::invalid_argument("Помилка R1: сума вагових балів має бути додатною.");
    }

    for (std::size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != cols) {
            throw std::invalid_argument("Помилка R1: некоректна розмірність рядка " + std::to_string(i));
        }
        for (double val : matrix[i]) {
            if (val < 0.0) {
                throw std::invalid_argument("Помилка R1: значення у матриці не можуть бути від'ємними.");
            }
        }
    }

    // Перевірка ненульової евклідової норми кожного стовпця
    for (std::size_t j = 0; j < cols; ++j) {
        double sq_sum = 0.0;
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            sq_sum += matrix[i][j] * matrix[i][j];
        }
        if (sq_sum <= EPS) {
            throw std::invalid_argument("Помилка R1: стовпець " + std::to_string(j) + " має нульову норму.");
        }
    }
}

// R2–R3. Розрахунок нормованих зважених векторів, ідеалу, антиідеалу, відстаней та близькості
TopsisResult solveTopsis(const std::vector<std::string>& names,
    const std::vector<std::vector<double>>& matrix,
    const std::vector<double>& weight_points,
    const std::vector<bool>& is_max_better) {
    validateTopsisInput(matrix, weight_points, is_max_better);

    std::size_t n_rows = matrix.size();
    std::size_t n_cols = is_max_better.size();

    TopsisResult res;
    double total_points = std::accumulate(weight_points.begin(), weight_points.end(), 0.0);
    res.weights.resize(n_cols);
    for (std::size_t j = 0; j < n_cols; ++j) {
        res.weights[j] = weight_points[j] / total_points;
    }

    // Обчислення евклідових норм стовпців N
    res.column_norms.assign(n_cols, 0.0);
    for (std::size_t j = 0; j < n_cols; ++j) {
        double sq_sum = 0.0;
        for (std::size_t i = 0; i < n_rows; ++i) {
            sq_sum += matrix[i][j] * matrix[i][j];
        }
        res.column_norms[j] = std::sqrt(sq_sum);
    }

    // Побудова зваженої нормованої матриці V без проміжного округлення
    res.rows.resize(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) {
        res.rows[i].index = static_cast<int>(i);
        res.rows[i].name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        res.rows[i].weighted_norm.resize(n_cols);
        for (std::size_t j = 0; j < n_cols; ++j) {
            res.rows[i].weighted_norm[j] = res.weights[j] * (matrix[i][j] / res.column_norms[j]);
        }
    }

    // Визначення ідеалу (A+) та антиідеалу (A-)
    res.ideal.resize(n_cols);
    res.anti_ideal.resize(n_cols);
    for (std::size_t j = 0; j < n_cols; ++j) {
        double col_min = res.rows[0].weighted_norm[j];
        double col_max = res.rows[0].weighted_norm[j];
        for (std::size_t i = 1; i < n_rows; ++i) {
            col_min = std::min(col_min, res.rows[i].weighted_norm[j]);
            col_max = std::max(col_max, res.rows[i].weighted_norm[j]);
        }
        if (is_max_better[j]) {
            res.ideal[j] = col_max;
            res.anti_ideal[j] = col_min;
        }
        else {
            res.ideal[j] = col_min;
            res.anti_ideal[j] = col_max;
        }
    }

    // Обчислення відстаней D+, D- та відносної близькості C
    std::vector<double> scores;
    scores.reserve(n_rows);
    for (std::size_t i = 0; i < n_rows; ++i) {
        double sq_ideal = 0.0;
        double sq_anti = 0.0;
        for (std::size_t j = 0; j < n_cols; ++j) {
            double diff_ideal = res.rows[i].weighted_norm[j] - res.ideal[j];
            double diff_anti = res.rows[i].weighted_norm[j] - res.anti_ideal[j];
            sq_ideal += diff_ideal * diff_ideal;
            sq_anti += diff_anti * diff_anti;
        }
        res.rows[i].dist_ideal = std::sqrt(sq_ideal);
        res.rows[i].dist_anti_ideal = std::sqrt(sq_anti);

        double denom = res.rows[i].dist_ideal + res.rows[i].dist_anti_ideal;
        res.rows[i].closeness = (denom > EPS) ? (res.rows[i].dist_anti_ideal / denom) : 0.0;
        scores.push_back(res.rows[i].closeness);
    }

    // Визначення переможців та відриву від другого місця
    std::vector<double> sorted_scores = scores;
    std::sort(sorted_scores.begin(), sorted_scores.end(), std::greater<double>());
    double best_score = sorted_scores[0];
    res.runner_up_gap = (sorted_scores.size() > 1) ? (sorted_scores[0] - sorted_scores[1]) : 0.0;

    for (std::size_t i = 0; i < n_rows; ++i) {
        if (std::abs(res.rows[i].closeness - best_score) <= EPS) {
            res.winners.push_back(res.rows[i].index);
        }
    }

    return res;
}

void printTopsisReport(const std::string& title, const TopsisResult& res) {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== " << title << " ===\n";
    std::cout << "Норми стовпців N: [" << res.column_norms[0] << ", "
        << res.column_norms[1] << ", " << res.column_norms[2] << "]\n";
    std::cout << "Ідеал A+:         [" << res.ideal[0] << ", "
        << res.ideal[1] << ", " << res.ideal[2] << "]\n";
    std::cout << "Антиідеал A-:     [" << res.anti_ideal[0] << ", "
        << res.anti_ideal[1] << ", " << res.anti_ideal[2] << "]\n\n";

    for (const auto& r : res.rows) {
        std::cout << "[" << r.index << "] " << std::left << std::setw(12) << r.name
            << " | v = [" << r.weighted_norm[0] << ", "
            << r.weighted_norm[1] << ", " << r.weighted_norm[2] << "]"
            << " | D+ = " << r.dist_ideal
            << " | D- = " << r.dist_anti_ideal
            << " | C = " << r.closeness << "\n";
    }

    std::cout << "\nКонтрольний вихід (переможець): [";
    for (std::size_t i = 0; i < res.winners.size(); ++i) {
        std::cout << res.winners[i] << (i + 1 < res.winners.size() ? ", " : "");
    }
    std::cout << "] | Відрив від 2-го місця: " << res.runner_up_gap << "\n\n";
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Вхідні дані Варіанта 12 та параметри [2, 5, 3]
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<double>> matrix = {
        {18.0, 69.0, 7.0},
        {45.0, 95.0, 16.0},
        {27.0, 86.0, 11.0},
        {31.0, 91.0, 13.0}
    };
    std::vector<double> weight_points = { 2.0, 5.0, 3.0 };
    std::vector<bool> directions = { false, true, false }; // min, max, min

    auto base_res = solveTopsis(names, matrix, weight_points, directions);
    printTopsisReport("Базовий розрахунок TOPSIS (Варіант 12)", base_res);

    // Перевірка контрольного виходу [0] та ручних розрахунків
    assert((base_res.winners == std::vector<int>{0}));
    assert(std::abs(base_res.column_norms[0] - 63.553127) < 1e-5);
    assert(std::abs(base_res.column_norms[1] - 171.647895) < 1e-5);
    assert(std::abs(base_res.column_norms[2] - 24.392622) < 1e-5);
    assert(std::abs(base_res.rows[0].closeness - 0.648192) < 1e-5);
    assert(std::abs(base_res.rows[2].closeness - 0.608470) < 1e-5);

    // 2. Обов'язковий експеримент (R5): час Волонтерів зростає з 7 до 12 днів
    auto exp_matrix = matrix;
    exp_matrix[0][2] = 12.0;
    auto exp_res = solveTopsis(names, exp_matrix, weight_points, directions);
    printTopsisReport("Експеримент R5 (час Волонтерів 7 -> 12 днів)", exp_res);
    assert((exp_res.winners == std::vector<int>{2}));
    assert(std::abs(exp_res.rows[2].closeness - 0.709926) < 1e-5);

    // Перевірка межі застосовності (вже при x0,2 = 8 днів перемагає варіант 2)
    auto border_matrix = matrix;
    border_matrix[0][2] = 8.0;
    assert((solveTopsis(names, border_matrix, weight_points, directions).winners == std::vector<int>{2}));

    // 3. Граничний випадок (малий відрив без раннього округлення) та помилковий вхід (R4)
    auto tight_res = solveTopsis({ "A", "B" }, { {10.0, 80.0, 10.0}, {10.001, 80.0, 10.0} }, { 1.0, 1.0, 1.0 }, directions);
    assert((tight_res.winners == std::vector<int>{0}));
    assert(tight_res.runner_up_gap > 0.0 && tight_res.runner_up_gap < 1e-3);
    std::cout << "Тест малого відриву без округлення пройдено (відрив = " << tight_res.runner_up_gap << ").\n";

    try {
        solveTopsis({ "A", "B" }, { {0.0, 80.0, 10.0}, {0.0, 90.0, 12.0} }, weight_points, directions);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу (нульовий стовпець) пройдено: " << ex.what() << "\n";
    }

    return 0;
}

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <cassert>
#include <clocale>

// Константи методу аналізу ієрархій (R1–R3)
constexpr double RI_N3 = 0.58;
constexpr double CR_THRESHOLD = 0.10;
constexpr double MIN_SAATY_JUDGMENT = 1.0 / 9.0;
constexpr double MAX_SAATY_JUDGMENT = 9.0;
constexpr double NORM_EPS = 1e-6;

struct AhpEvaluation {
    std::vector<std::vector<double>> reciprocal_matrix;
    std::vector<double> criteria_weights;
    double lambda_max;
    double eigen_residual_norm;
    double ci;
    double cr;
    bool review_required;
    std::pair<int, int> most_inconsistent_pair;
    std::vector<double> global_priorities;
    std::vector<int> winners;
};

// R1. Валідація локальної матриці L та трьох парних суджень критеріїв
void validateAhpInput(const std::vector<std::vector<double>>& local_matrix,
    const std::vector<double>& judgments) {
    if (local_matrix.empty() || judgments.size() != 3) {
        throw std::invalid_argument("Помилка R1: очікується непорожня матриця альтернатив і рівно 3 судження критеріїв.");
    }
    for (double j_val : judgments) {
        if (j_val < MIN_SAATY_JUDGMENT - NORM_EPS || j_val > MAX_SAATY_JUDGMENT + NORM_EPS) {
            throw std::invalid_argument("Помилка R1: судження виходить за межі шкали Сааті [1/9, 9].");
        }
    }
    std::size_t n_alts = local_matrix.size();
    for (std::size_t i = 0; i < n_alts; ++i) {
        if (local_matrix[i].size() != 3) {
            throw std::invalid_argument("Помилка R1: кожен рядок локальної матриці має містити 3 критерії.");
        }
        for (double val : local_matrix[i]) {
            if (val < 0.0) {
                throw std::invalid_argument("Помилка R1: локальні пріоритети не можуть бути від'ємними.");
            }
        }
    }
    for (std::size_t col = 0; col < 3; ++col) {
        double col_sum = 0.0;
        for (std::size_t row = 0; row < n_alts; ++row) {
            col_sum += local_matrix[row][col];
        }
        if (std::abs(col_sum - 1.0) > NORM_EPS) {
            throw std::invalid_argument("Помилка R1: сума елементів стовпця локальної матриці не дорівнює 1.");
        }
    }
}

// R2–R3. Побудова взаємної матриці, розрахунок ваг, залишку власного рівняння, CI/CR і глобальних пріоритетів
AhpEvaluation solveAhp(const std::vector<std::vector<double>>& local_matrix,
    const std::vector<double>& judgments) {
    validateAhpInput(local_matrix, judgments);

    AhpEvaluation res;
    res.reciprocal_matrix = {
        {1.0, judgments[0], judgments[1]},
        {1.0 / judgments[0], 1.0, judgments[2]},
        {1.0 / judgments[1], 1.0 / judgments[2], 1.0}
    };

    // Головний власний вектор матриці 3x3 (метод геометричного середнього)
    std::vector<double> geom(3, 1.0);
    double geom_sum = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        double prod = res.reciprocal_matrix[i][0] * res.reciprocal_matrix[i][1] * res.reciprocal_matrix[i][2];
        geom[i] = std::cbrt(prod);
        geom_sum += geom[i];
    }

    res.criteria_weights.resize(3);
    for (std::size_t i = 0; i < 3; ++i) {
        res.criteria_weights[i] = geom[i] / geom_sum;
    }

    // Обчислення A * w та головного власного значення lambda_max
    std::vector<double> aw(3, 0.0);
    double lambda_sum = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            aw[i] += res.reciprocal_matrix[i][j] * res.criteria_weights[j];
        }
        lambda_sum += aw[i] / res.criteria_weights[i];
    }
    res.lambda_max = lambda_sum / 3.0;

    // Норма залишку власного рівняння r = A * w - lambda_max * w
    double sq_residual = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        double diff = aw[i] - res.lambda_max * res.criteria_weights[i];
        sq_residual += diff * diff;
    }
    res.eigen_residual_norm = std::sqrt(sq_residual);

    // Індекс та відношення узгодженості (CI, CR)
    res.ci = std::max(0.0, (res.lambda_max - 3.0) / 2.0);
    res.cr = res.ci / RI_N3;
    res.review_required = (res.cr > CR_THRESHOLD);

    // Пошук пари з найбільшим відхиленням узгодженості для рішення про перегляд (R3)
    double max_dev = -1.0;
    res.most_inconsistent_pair = { 0, 1 };
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            double ideal_ratio = res.criteria_weights[static_cast<std::size_t>(i)] /
                res.criteria_weights[static_cast<std::size_t>(j)];
            double dev = std::abs(res.reciprocal_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] - ideal_ratio);
            if (dev > max_dev) {
                max_dev = dev;
                res.most_inconsistent_pair = { i, j };
            }
        }
    }

    // Синтез глобальних пріоритетів альтернатив P = L * w
    std::size_t n_alts = local_matrix.size();
    res.global_priorities.assign(n_alts, 0.0);
    double best_score = -1.0;
    for (std::size_t i = 0; i < n_alts; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            res.global_priorities[i] += local_matrix[i][j] * res.criteria_weights[j];
        }
        best_score = std::max(best_score, res.global_priorities[i]);
    }

    for (std::size_t i = 0; i < n_alts; ++i) {
        if (std::abs(res.global_priorities[i] - best_score) <= NORM_EPS) {
            res.winners.push_back(static_cast<int>(i));
        }
    }

    return res;
}

void printAhpReport(const std::string& title,
    const std::vector<std::string>& alt_names,
    const AhpEvaluation& eval) {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== " << title << " ===\n";
    std::cout << "Вектор ваг критеріїв w: ["
        << eval.criteria_weights[0] << ", "
        << eval.criteria_weights[1] << ", "
        << eval.criteria_weights[2] << "]\n";
    std::cout << "lambda_max = " << eval.lambda_max
        << " | Залишок ||Aw - lw|| = " << eval.eigen_residual_norm
        << " | CI = " << eval.ci
        << " | CR = " << eval.cr << "\n";

    if (eval.review_required) {
        std::cout << "Статус узгодженості: ВІДХИЛЕНО (CR > 0.10). Рекомендовано переглянути пару ("
            << eval.most_inconsistent_pair.first << ", "
            << eval.most_inconsistent_pair.second << ").\n";
    }
    else {
        std::cout << "Статус узгодженості: ДОПУСТИМО (CR <= 0.10).\n";
    }

    for (std::size_t i = 0; i < eval.global_priorities.size(); ++i) {
        std::cout << "  [" << i << "] " << std::left << std::setw(12) << alt_names[i]
            << " -> глобальний пріоритет P = " << eval.global_priorities[i] << "\n";
    }

    std::cout << "Контрольний вихід: [[";
    for (std::size_t i = 0; i < 3; ++i) {
        std::cout << eval.criteria_weights[i] << (i < 2 ? ", " : "");
    }
    std::cout << "], " << std::setprecision(0) << eval.lambda_max
        << ", " << eval.cr << ", [";
    for (std::size_t i = 0; i < eval.winners.size(); ++i) {
        std::cout << eval.winners[i] << (i + 1 < eval.winners.size() ? ", " : "");
    }
    std::cout << "]]\n\n";
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Вхідні дані Варіанта 12
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки" };
    std::vector<std::vector<double>> local_matrix = {
        {0.2, 0.5, 0.6},
        {0.3, 0.4, 0.2},
        {0.5, 0.1, 0.2}
    };
    std::vector<double> base_judgments = { 2.0, 3.0, 1.5 };

    auto base_eval = solveAhp(local_matrix, base_judgments);
    printAhpReport("Базовий розрахунок МАІ (Варіант 12)", names, base_eval);

    // Перевірка контрольного виходу [[0.545455, 0.272727, 0.181818], 3, 0, [0]]
    assert(std::abs(base_eval.criteria_weights[0] - 0.545455) < 1e-5);
    assert(std::abs(base_eval.criteria_weights[1] - 0.272727) < 1e-5);
    assert(std::abs(base_eval.criteria_weights[2] - 0.181818) < 1e-5);
    assert(std::abs(base_eval.lambda_max - 3.0) < 1e-6);
    assert(std::abs(base_eval.cr - 0.0) < 1e-6);
    assert(std::abs(base_eval.eigen_residual_norm - 0.0) < 1e-6);
    assert((base_eval.winners == std::vector<int>{0}));

    // 2. Обов'язковий експеримент (R5): зміна пари (0, 2) з 3 на 5 (згода анотувальників та повторна розмітка)
    auto exp_eval = solveAhp(local_matrix, { 2.0, 5.0, 1.5 });
    printAhpReport("Експеримент R5 (зміна пари a02: 3 -> 5)", names, exp_eval);
    assert(!exp_eval.review_required && exp_eval.cr < 0.03);
    assert((exp_eval.winners == std::vector<int>{2}));

    // Перевірка межі переходу лідера між a02 = 3.74 (лідер 0) та a02 = 3.75 (лідер 2)
    assert((solveAhp(local_matrix, { 2.0, 3.74, 1.5 }).winners == std::vector<int>{0}));
    assert((solveAhp(local_matrix, { 2.0, 3.75, 1.5 }).winners == std::vector<int>{2}));

    // 3. Граничний тест (R3, R4): [2, 9, 1.5] -> CR = 0.1169 > 0.10 (відхилення суджень)
    auto boundary_eval = solveAhp(local_matrix, { 2.0, 9.0, 1.5 });
    printAhpReport("Граничний випадок R4 ([2, 9, 1.5] — перевищення CR > 0.10)", names, boundary_eval);
    assert(boundary_eval.review_required);
    assert((boundary_eval.most_inconsistent_pair == std::pair<int, int>{0, 2}));

    // 4. Помилковий вхід (R4): ненормований стовпець локальної матриці
    try {
        solveAhp({ {0.5, 0.5, 0.6}, {0.3, 0.4, 0.2}, {0.5, 0.1, 0.2} }, base_judgments);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу пройдено: " << ex.what() << "\n";
    }

    return 0;
}

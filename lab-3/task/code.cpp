#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include <cassert>
#include <clocale>

struct AltEvaluation {
    int index;
    std::string name;
    int quality;
    double value;
    double v_min;
    double v_max;
    std::string zone;
    bool target_feasible;
};

// Перевірка коректності шкали та порогів (R1, R4)
void validateData(const std::vector<std::vector<int>>& matrix, int t1, int t2) {
    if (matrix.empty()) {
        throw std::invalid_argument("Помилка: вхідна матриця порожня.");
    }
    if (t1 <= 0 || t2 >= 100 || t1 >= t2) {
        throw std::invalid_argument("Помилка: некоректні пороги шкали (потрібно 0 < T1 < T2 < 100).");
    }
    for (size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != 3) {
            throw std::invalid_argument("Помилка: некоректна розмірність рядка " + std::to_string(i));
        }
        int q = matrix[i][1];
        if (q < 0 || q > 100) {
            throw std::invalid_argument("Помилка: значення якості поза шкалою [0, 100] у рядку " + std::to_string(i));
        }
    }
}

// Кусочно-лінійна функція цінності v(x1) з вузлами (0, 0.0), (75, 0.2), (90, 0.8), (100, 1.0) (R3)
double computePiecewiseValue(double x, double t1 = 75.0, double t2 = 90.0) {
    if (x < 0.0) x = 0.0;
    if (x > 100.0) x = 100.0;

    if (x < t1) {
        return 0.2 * (x / t1);
    }
    else if (x < t2) {
        return 0.2 + 0.6 * ((x - t1) / (t2 - t1));
    }
    else {
        return 0.8 + 0.2 * ((x - t2) / (100.0 - t2));
    }
}

std::vector<AltEvaluation> evaluateScale(
    const std::vector<std::string>& names,
    const std::vector<std::vector<int>>& matrix,
    int t1,
    int t2,
    double uncertainty = 2.0) {

    validateData(matrix, t1, t2);
    std::vector<AltEvaluation> results;

    for (size_t i = 0; i < matrix.size(); ++i) {
        AltEvaluation item;
        item.index = static_cast<int>(i);
        item.name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        item.quality = matrix[i][1];
        item.value = computePiecewiseValue(item.quality, t1, t2);
        item.v_min = computePiecewiseValue(item.quality - uncertainty, t1, t2);
        item.v_max = computePiecewiseValue(item.quality + uncertainty, t1, t2);

        if (item.quality < t1) {
            item.zone = "Брак (<75%)";
            item.target_feasible = false;
        }
        else if (item.quality < t2) {
            item.zone = "Базова (75..89%)";
            item.target_feasible = false;
        }
        else {
            item.zone = "Цільова (>=90%)";
            item.target_feasible = true;
        }
        results.push_back(item);
    }
    return results;
}

std::vector<int> getTargetIndices(const std::vector<AltEvaluation>& evals) {
    std::vector<int> indices;
    for (const auto& e : evals) {
        if (e.target_feasible) indices.push_back(e.index);
    }
    return indices;
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Дані Варіанта 12
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<int>> matrix = {
        {18, 69, 7},
        {45, 95, 16},
        {27, 86, 11},
        {31, 91, 13}
    };
    int t1 = 75, t2 = 90;

    auto results = evaluateScale(names, matrix, t1, t2, 2.0);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== Оцінювання за шкалою якості та ламаною цінності (Варіант 12) ===\n";

    for (const auto& r : results) {
        std::cout << "[" << r.index << "] " << std::left << std::setw(12) << r.name
            << " | x1 = " << std::setw(3) << r.quality << "%"
            << " | v = " << r.value
            << " | Інтервал v (±2%): [" << r.v_min << ", " << r.v_max << "]"
            << " | " << r.zone << "\n";
    }

    auto valid = getTargetIndices(results);
    std::cout << "\nКонтрольний вихід цільової групи (x1 >= 90%): [";
    for (size_t i = 0; i < valid.size(); ++i) {
        std::cout << valid[i] << (i + 1 < valid.size() ? ", " : "");
    }
    std::cout << "]\n\n";

    // Перевірка контрольного виходу [1, 3]
    assert((valid == std::vector<int>{1, 3}));

    // 2. Перевірка неперервності перехідних точок та граничних випадків (R3, R4)
    assert(std::abs(computePiecewiseValue(75.0) - 0.200) < 1e-9);
    assert(std::abs(computePiecewiseValue(90.0) - 0.800) < 1e-9);
    auto boundary = evaluateScale({ "Межа_90" }, { {20, 90, 10} }, t1, t2);
    assert((getTargetIndices(boundary) == std::vector<int>{0}));
    std::cout << "Тест перехідних точок (75 -> 0.200, 90 -> 0.800) пройдено.\n";

    // 3. Перевірка помилкового входу (R4)
    try {
        evaluateScale({ "Помилка" }, { {20, 105, 10} }, t1, t2);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу пройдено: " << ex.what() << "\n";
    }

    return 0;
}

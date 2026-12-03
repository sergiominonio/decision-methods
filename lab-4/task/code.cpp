#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cassert>
#include <clocale>

struct ColumnBounds {
    int min_val;
    int max_val;
    bool is_max_better;
    bool is_constant;
};

struct NormRow {
    int index;
    std::string name;
    std::vector<double> z;
    double mean_score;
};

struct NormReport {
    std::vector<ColumnBounds> bounds;
    std::vector<int> constant_columns;
    std::vector<NormRow> rows;
};

// Перевірка коректності вхідних даних (R1, R4)
void validateMatrix(const std::vector<std::vector<int>>& matrix,
    const std::vector<bool>& is_max_better) {
    if (matrix.empty() || is_max_better.empty()) {
        throw std::invalid_argument("Помилка: матриця або список напрямів порожні.");
    }
    size_t cols = is_max_better.size();
    for (size_t i = 0; i < matrix.size(); ++i) {
        if (matrix[i].size() != cols) {
            throw std::invalid_argument("Помилка: некоректна кількість стовпців у рядку " + std::to_string(i));
        }
        for (size_t j = 0; j < cols; ++j) {
            if (matrix[i][j] < 0) {
                throw std::invalid_argument("Помилка: від'ємне значення у рядку " + std::to_string(i));
            }
            if (j == 1 && matrix[i][j] > 100) {
                throw std::invalid_argument("Помилка: якість перевищує 100% у рядку " + std::to_string(i));
            }
        }
    }
}

// Min-max нормування з урахуванням напряму та сталих стовпців (R2)
NormReport normalizeMinMax(const std::vector<std::string>& names,
    const std::vector<std::vector<int>>& matrix,
    const std::vector<bool>& is_max_better,
    const std::vector<std::pair<int, int>>& fixed_bounds = {}) {
    validateMatrix(matrix, is_max_better);
    size_t n_rows = matrix.size();
    size_t n_cols = is_max_better.size();

    NormReport report;
    report.bounds.resize(n_cols);

    for (size_t j = 0; j < n_cols; ++j) {
        int c_min = matrix[0][j];
        int c_max = matrix[0][j];

        if (!fixed_bounds.empty() && fixed_bounds.size() == n_cols) {
            c_min = fixed_bounds[j].first;
            c_max = fixed_bounds[j].second;
        }
        else {
            for (size_t i = 1; i < n_rows; ++i) {
                c_min = std::min(c_min, matrix[i][j]);
                c_max = std::max(c_max, matrix[i][j]);
            }
        }

        bool is_const = (c_max == c_min);
        report.bounds[j] = { c_min, c_max, is_max_better[j], is_const };
        if (is_const) {
            report.constant_columns.push_back(static_cast<int>(j));
        }
    }

    for (size_t i = 0; i < n_rows; ++i) {
        NormRow row;
        row.index = static_cast<int>(i);
        row.name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        double sum = 0.0;

        for (size_t j = 0; j < n_cols; ++j) {
            double val = 0.0;
            if (!report.bounds[j].is_constant) {
                double span = static_cast<double>(report.bounds[j].max_val - report.bounds[j].min_val);
                if (report.bounds[j].is_max_better) {
                    val = (matrix[i][j] - report.bounds[j].min_val) / span;
                }
                else {
                    val = (report.bounds[j].max_val - matrix[i][j]) / span;
                }
            }
            row.z.push_back(val);
            sum += val;
        }
        row.mean_score = sum / static_cast<double>(n_cols);
        report.rows.push_back(row);
    }

    return report;
}

void printNormReport(const std::string& title, const NormReport& rep) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== " << title << " ===\n";
    std::cout << "Межі стовпців: ";
    for (size_t j = 0; j < rep.bounds.size(); ++j) {
        std::cout << "x" << j << "=[" << rep.bounds[j].min_val << ", " << rep.bounds[j].max_val << "]("
            << (rep.bounds[j].is_max_better ? "max" : "min") << ") ";
    }
    std::cout << "\nСталі стовпці: [";
    for (size_t i = 0; i < rep.constant_columns.size(); ++i) {
        std::cout << rep.constant_columns[i] << (i + 1 < rep.constant_columns.size() ? ", " : "");
    }
    std::cout << "]\n";

    for (const auto& r : rep.rows) {
        std::cout << "[" << r.index << "] " << std::left << std::setw(18) << r.name << " | z = [";
        for (size_t j = 0; j < r.z.size(); ++j) {
            std::cout << r.z[j] << (j + 1 < r.z.size() ? ", " : "");
        }
        std::cout << "] | Середня = " << r.mean_score << "\n";
    }
    std::cout << "\n";
}

int main() {
    setlocale(LC_ALL, "");

    // 1. Вхідні дані Варіанта 12 (параметри [])
    std::vector<std::string> names = { "Волонтери", "Експерти", "Зразки", "Команда" };
    std::vector<std::vector<int>> matrix = {
        {18, 69, 7},
        {45, 95, 16},
        {27, 86, 11},
        {31, 91, 13}
    };
    std::vector<bool> directions = { false, true, false }; // min, max, min

    auto base_rep = normalizeMinMax(names, matrix, directions);
    printNormReport("Базове min-max нормування (Варіант 12)", base_rep);

    // Перевірка контрольного виходу [] (відсутність сталих стовпців) та ручного розрахунку
    assert(base_rep.constant_columns.empty());
    assert(std::abs(base_rep.rows[2].mean_score - 0.625356) < 1e-4);

    // 2. Порівняння відносних і фіксованих меж для нового кандидата [35, 92, 14] (R3)
    auto ext_names = names;
    ext_names.push_back("Гібрид");
    auto ext_matrix = matrix;
    ext_matrix.push_back({ 35, 92, 14 });

    auto rel_rep = normalizeMinMax(ext_names, ext_matrix, directions);
    auto fix_rep = normalizeMinMax(ext_names, ext_matrix, directions, { {10, 50}, {60, 100}, {5, 20} });
    std::cout << "Кандидат [35, 92, 14] -> Відносні межі середня: " << std::fixed << std::setprecision(3)
        << rel_rep.rows[4].mean_score << " | Фіксовані межі середня: " << fix_rep.rows[4].mean_score << "\n\n";

    // 3. Експеримент (R5): додавання екстремального рядка [60, 99, 25]
    auto exp_names = names;
    exp_names.push_back("Консенсус-аудит");
    auto exp_matrix = matrix;
    exp_matrix.push_back({ 60, 99, 25 });

    auto exp_rep = normalizeMinMax(exp_names, exp_matrix, directions);
    printNormReport("Експеримент R5 (+ екстремальний рядок [60, 99, 25])", exp_rep);

    // 4. Граничний тест (сталий стовпець) та помилковий вхід (R4)
    auto const_rep = normalizeMinMax({ "A", "B" }, { {10, 80, 5}, {20, 80, 9} }, directions);
    assert((const_rep.constant_columns == std::vector<int>{1}));
    std::cout << "Тест сталого стовпця пройдено: індекс [1], z1 = " << const_rep.rows[0].z[1] << "\n";

    try {
        normalizeMinMax({ "Помилка" }, { {10, 120, 5} }, directions);
    }
    catch (const std::invalid_argument& ex) {
        std::cout << "Тест помилкового входу пройдено: " << ex.what() << "\n";
    }

    return 0;
}

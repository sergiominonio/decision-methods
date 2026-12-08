#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <clocale>

struct DecisionResult {
    std::vector<int> waldLeaders;
    std::vector<int> savageLeaders;
    std::vector<int> hurwiczLeaders;
    std::vector<int> maximaxLeaders;
    std::vector<int> laplaceLeaders;

    std::vector<double> rowMin;
    std::vector<double> rowMax;
    std::vector<std::vector<double>> regretMatrix;
    std::vector<double> rowMaxRegret;
    std::vector<double> rowHurwicz;
    std::vector<double> rowLaplace;
};

struct HurwiczThresholds {
    double switch0To2;
    double switch2To1;
};

constexpr double kEpsilon = 1e-9;

bool nearlyEqual(double a, double b, double eps = kEpsilon) noexcept {
    return std::fabs(a - b) <= eps;
}

std::vector<int> findArgMax(const std::vector<double>& values) {
    const double best = *std::max_element(values.begin(), values.end());
    std::vector<int> leaders;
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (nearlyEqual(values[i], best)) {
            leaders.push_back(i);
        }
    }
    return leaders;
}

std::vector<int> findArgMin(const std::vector<double>& values) {
    const double best = *std::min_element(values.begin(), values.end());
    std::vector<int> leaders;
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (nearlyEqual(values[i], best)) {
            leaders.push_back(i);
        }
    }
    return leaders;
}

DecisionResult evaluateWithoutProbabilities(
    const std::vector<std::vector<double>>& matrix,
    double alpha) {
    if (matrix.empty() || matrix[0].empty()) {
        throw std::invalid_argument("Матриця виграшів не може бути порожньою");
    }
    if (alpha < 0.0 || alpha > 1.0 || std::isnan(alpha)) {
        throw std::invalid_argument("Коефіцієнт Гурвіца alpha має належати відрізку [0, 1]");
    }

    const std::size_t rows = matrix.size();
    const std::size_t cols = matrix[0].size();
    for (const auto& row : matrix) {
        if (row.size() != cols) {
            throw std::invalid_argument("Матриця виграшів має бути прямокутною");
        }
    }

    DecisionResult res;
    res.rowMin.resize(rows);
    res.rowMax.resize(rows);
    res.regretMatrix.assign(rows, std::vector<double>(cols, 0.0));
    res.rowMaxRegret.resize(rows);
    res.rowHurwicz.resize(rows);
    res.rowLaplace.resize(rows);

    std::vector<double> colMax(cols, 0.0);
    for (std::size_t j = 0; j < cols; ++j) {
        double bestInCol = matrix[0][j];
        for (std::size_t i = 1; i < rows; ++i) {
            bestInCol = std::max(bestInCol, matrix[i][j]);
        }
        colMax[j] = bestInCol;
    }

    for (std::size_t i = 0; i < rows; ++i) {
        res.rowMin[i] = *std::min_element(matrix[i].begin(), matrix[i].end());
        res.rowMax[i] = *std::max_element(matrix[i].begin(), matrix[i].end());

        double maxRegret = 0.0;
        for (std::size_t j = 0; j < cols; ++j) {
            const double regret = colMax[j] - matrix[i][j];
            res.regretMatrix[i][j] = regret;
            maxRegret = std::max(maxRegret, regret);
        }
        res.rowMaxRegret[i] = maxRegret;

        res.rowHurwicz[i] = alpha * res.rowMax[i] + (1.0 - alpha) * res.rowMin[i];

        const double sum = std::accumulate(matrix[i].begin(), matrix[i].end(), 0.0);
        res.rowLaplace[i] = sum / static_cast<double>(cols);
    }

    res.waldLeaders = findArgMax(res.rowMin);
    res.savageLeaders = findArgMin(res.rowMaxRegret);
    res.hurwiczLeaders = findArgMax(res.rowHurwicz);
    res.maximaxLeaders = findArgMax(res.rowMax);
    res.laplaceLeaders = findArgMax(res.rowLaplace);

    return res;
}

HurwiczThresholds computeCourierThresholds(const DecisionResult& res) {
    // H0(a) = min0 + (max0 - min0) * a
    // H1(a) = min1 + (max1 - min1) * a
    // H2(a) = min2 + (max2 - min2) * a
    const double spread0 = res.rowMax[0] - res.rowMin[0];
    const double spread1 = res.rowMax[1] - res.rowMin[1];
    const double spread2 = res.rowMax[2] - res.rowMin[2];

    const double a02 = (res.rowMin[0] - res.rowMin[2]) / (spread2 - spread0);
    const double a21 = (res.rowMin[2] - res.rowMin[1]) / (spread1 - spread2);
    return { a02, a21 };
}

void printLeadersVector(const std::vector<int>& leaders) {
    std::cout << "[";
    for (std::size_t i = 0; i < leaders.size(); ++i) {
        std::cout << leaders[i] << (i + 1 < leaders.size() ? ", " : "");
    }
    std::cout << "]";
}

void runAutomatedVerificationTests() {
    const std::vector<std::vector<double>> baseMatrix = {
        { 20.0, 20.0, 20.0 },
        {  6.0, 24.0, 39.0 },
        { 13.0, 22.0, 31.0 }
    };
    const double alpha = 0.55;

    // 1. R2 & R4: Незалежна перевірка контрольного виходу [[0], [2], [1], [1]] та ручних значень
    const DecisionResult baseRes = evaluateWithoutProbabilities(baseMatrix, alpha);
    assert((baseRes.waldLeaders == std::vector<int>{ 0 }));
    assert((baseRes.savageLeaders == std::vector<int>{ 2 }));
    assert((baseRes.hurwiczLeaders == std::vector<int>{ 1 }));
    assert((baseRes.maximaxLeaders == std::vector<int>{ 1 }));
    assert((baseRes.laplaceLeaders == std::vector<int>{ 1 }));

    assert(nearlyEqual(baseRes.rowHurwicz[0], 20.00));
    assert(nearlyEqual(baseRes.rowHurwicz[1], 24.15));
    assert(nearlyEqual(baseRes.rowHurwicz[2], 22.90));
    assert(nearlyEqual(baseRes.rowMaxRegret[0], 19.0));
    assert(nearlyEqual(baseRes.rowMaxRegret[1], 14.0));
    assert(nearlyEqual(baseRes.rowMaxRegret[2], 8.0));

    // 2. R3: Перевірка порогів перемикання правила Гурвіца
    const HurwiczThresholds baseThresholds = computeCourierThresholds(baseRes);
    assert(nearlyEqual(baseThresholds.switch0To2, 7.0 / 18.0));
    assert(nearlyEqual(baseThresholds.switch2To1, 7.0 / 15.0));

    // 3. R4: Граничні випадки (точний поріг 7/15, alpha = 0.0, alpha = 1.0)
    const DecisionResult boundaryThreshold = evaluateWithoutProbabilities(baseMatrix, 7.0 / 15.0);
    assert((boundaryThreshold.hurwiczLeaders == std::vector<int>{ 1, 2 }));
    assert(nearlyEqual(boundaryThreshold.rowHurwicz[1], 21.40));
    assert(nearlyEqual(boundaryThreshold.rowHurwicz[2], 21.40));

    const DecisionResult boundaryZero = evaluateWithoutProbabilities(baseMatrix, 0.0);
    assert((boundaryZero.hurwiczLeaders == std::vector<int>{ 0 }));

    const DecisionResult boundaryOne = evaluateWithoutProbabilities(baseMatrix, 1.0);
    assert((boundaryOne.hurwiczLeaders == std::vector<int>{ 1 }));

    // 4. R4: Помилкові випадки (некоректний alpha та непрямокутна матриця)
    bool caughtNegativeAlpha = false;
    try {
        (void)evaluateWithoutProbabilities(baseMatrix, -0.15);
    }
    catch (const std::invalid_argument&) {
        caughtNegativeAlpha = true;
    }
    assert(caughtNegativeAlpha);

    bool caughtHighAlpha = false;
    try {
        (void)evaluateWithoutProbabilities(baseMatrix, 1.25);
    }
    catch (const std::invalid_argument&) {
        caughtHighAlpha = true;
    }
    assert(caughtHighAlpha);

    bool caughtRaggedMatrix = false;
    try {
        (void)evaluateWithoutProbabilities({ { 20.0, 20.0 }, { 6.0 } }, 0.55);
    }
    catch (const std::invalid_argument&) {
        caughtRaggedMatrix = true;
    }
    assert(caughtRaggedMatrix);

    // 5. R5: Обов'язковий експеримент (додавання сценарію "пікова ціна доставки" [20, 46, 34])
    const std::vector<std::vector<double>> peakMatrix = {
        { 20.0, 20.0, 20.0, 20.0 },
        {  6.0, 24.0, 39.0, 46.0 },
        { 13.0, 22.0, 31.0, 34.0 }
    };
    const DecisionResult peakRes = evaluateWithoutProbabilities(peakMatrix, alpha);
    assert((peakRes.hurwiczLeaders == std::vector<int>{ 1 }));
    assert(nearlyEqual(peakRes.rowHurwicz[0], 20.00));
    assert(nearlyEqual(peakRes.rowHurwicz[1], 28.00));
    assert(nearlyEqual(peakRes.rowHurwicz[2], 24.55));

    const HurwiczThresholds peakThresholds = computeCourierThresholds(peakRes);
    assert(nearlyEqual(peakThresholds.switch0To2, 7.0 / 21.0));
    assert(nearlyEqual(peakThresholds.switch2To1, 7.0 / 19.0));
}

int main() {
    setlocale(LC_ALL, "");
    runAutomatedVerificationTests();

    const std::vector<std::string_view> names = {
        "0 = Договір",
        "1 = Години",
        "2 = Змішана"
    };

    const std::vector<std::vector<double>> baseMatrix = {
        { 20.0, 20.0, 20.0 },
        {  6.0, 24.0, 39.0 },
        { 13.0, 22.0, 31.0 }
    };
    const double alpha = 0.55;

    const DecisionResult resA = evaluateWithoutProbabilities(baseMatrix, alpha);
    const HurwiczThresholds threshA = computeCourierThresholds(resA);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Варіант 12. Кур'єрська служба (Модель A: базова) ===\n";
    for (std::size_t i = 0; i < baseMatrix.size(); ++i) {
        std::cout << names[i]
            << " | min = " << resA.rowMin[i]
            << " | max = " << resA.rowMax[i]
            << " | maxRegret = " << resA.rowMaxRegret[i]
            << " | Hurwicz(0.55) = " << resA.rowHurwicz[i] << "\n";
    }

    std::cout << "Контрольний вихід [Вальд, Севідж, Гурвіц, Максимакс]: [";
    printLeadersVector(resA.waldLeaders);
    std::cout << ", ";
    printLeadersVector(resA.savageLeaders);
    std::cout << ", ";
    printLeadersVector(resA.hurwiczLeaders);
    std::cout << ", ";
    printLeadersVector(resA.maximaxLeaders);
    std::cout << "]\n";

    std::cout << "Пороги Гурвіца (Модель A): alpha(0->2) = " << threshA.switch0To2
        << ", alpha(2->1) = " << threshA.switch2To1
        << ", запас стійкості лідера 1 = " << (alpha - threshA.switch2To1) << "\n\n";

    // Експеримент: додавання обставини "пікова ціна доставки"
    const std::vector<std::vector<double>> peakMatrix = {
        { 20.0, 20.0, 20.0, 20.0 },
        {  6.0, 24.0, 39.0, 46.0 },
        { 13.0, 22.0, 31.0, 34.0 }
    };
    const DecisionResult resB = evaluateWithoutProbabilities(peakMatrix, alpha);
    const HurwiczThresholds threshB = computeCourierThresholds(resB);

    std::cout << "=== Експеримент (Модель B: додано 'пікова ціна доставки' [20, 46, 34]) ===\n";
    for (std::size_t i = 0; i < peakMatrix.size(); ++i) {
        std::cout << names[i]
            << " | min = " << resB.rowMin[i]
            << " | max = " << resB.rowMax[i]
            << " | Hurwicz(0.55) = " << resB.rowHurwicz[i] << "\n";
    }
    std::cout << "Нові пороги Гурвіца (Модель B): alpha(0->2) = " << threshB.switch0To2
        << ", alpha(2->1) = " << threshB.switch2To1
        << ", новий запас стійкості лідера 1 = " << (alpha - threshB.switch2To1) << "\n";

    return 0;
}

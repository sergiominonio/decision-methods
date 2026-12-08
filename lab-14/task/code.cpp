#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <clocale>

struct PairIntersection {
    int firstAlt;
    int secondAlt;
    double rootQ;
    double valueAtRoot;
    bool inUnitInterval;
};

struct EnvelopeSegment {
    double qStart;
    double qEnd;
    int leaderAlt;
};

struct AnalysisReport {
    double queryQ;
    std::vector<double> scoresAtQ;
    std::vector<int> leadersAtQ;
    double minMarginAtQ;
    int runnerUpAtQ;
    std::vector<PairIntersection> allIntersections;
    std::vector<EnvelopeSegment> upperEnvelope;
};

constexpr double kEps = 1e-9;

bool nearlyEqual(double a, double b, double eps = kEps) noexcept {
    return std::fabs(a - b) <= eps;
}

double evalAffine(const std::vector<double>& row, double q) noexcept {
    return q * row[0] + (1.0 - q) * row[1];
}

void validateInputs(const std::vector<std::vector<double>>& matrix, double q) {
    if (matrix.size() < 2) {
        throw std::invalid_argument("Матриця має містити щонайменше дві альтернативи");
    }
    if (q < 0.0 || q > 1.0 || std::isnan(q)) {
        throw std::invalid_argument("Параметр q має належати відрізку [0, 1]");
    }
    for (const auto& row : matrix) {
        if (row.size() != 2) {
            throw std::invalid_argument("Кожен рядок матриці має містити рівно 2 виміри");
        }
        if (row[0] < 0.0 || row[0] > 1.0 || row[1] < 0.0 || row[1] > 1.0 ||
            std::isnan(row[0]) || std::isnan(row[1])) {
            throw std::invalid_argument("Усі оцінки якості в матриці мають належати [0, 1]");
        }
    }
}

AnalysisReport analyzeCorpusAnnotation(
    const std::vector<std::vector<double>>& matrix,
    double q) {
    validateInputs(matrix, q);

    const int n = static_cast<int>(matrix.size());
    AnalysisReport report{};
    report.queryQ = q;
    report.scoresAtQ.resize(n);

    for (int i = 0; i < n; ++i) {
        report.scoresAtQ[i] = evalAffine(matrix[i], q);
    }

    const double maxScore = *std::max_element(report.scoresAtQ.begin(), report.scoresAtQ.end());
    for (int i = 0; i < n; ++i) {
        if (nearlyEqual(report.scoresAtQ[i], maxScore)) {
            report.leadersAtQ.push_back(i);
        }
    }

    // Обчислення найменшого відриву при заданому q
    if (report.leadersAtQ.size() > 1) {
        report.minMarginAtQ = 0.0;
        report.runnerUpAtQ = report.leadersAtQ[1];
    }
    else {
        double secondBest = -1.0;
        int runnerUp = -1;
        for (int i = 0; i < n; ++i) {
            if (i == report.leadersAtQ[0]) {
                continue;
            }
            if (report.scoresAtQ[i] > secondBest) {
                secondBest = report.scoresAtQ[i];
                runnerUp = i;
            }
        }
        report.minMarginAtQ = maxScore - secondBest;
        report.runnerUpAtQ = runnerUp;
    }

    // Пошук усіх попарних перетинів афінних моделей
    std::vector<double> splitPoints = { 0.0, 1.0 };
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double slopeI = matrix[i][0] - matrix[i][1];
            const double slopeJ = matrix[j][0] - matrix[j][1];
            const double denom = slopeI - slopeJ;
            if (!nearlyEqual(denom, 0.0)) {
                const double root = (matrix[j][1] - matrix[i][1]) / denom;
                const double val = evalAffine(matrix[i], root);
                const bool inUnit = (root >= -kEps && root <= 1.0 + kEps);
                report.allIntersections.push_back(PairIntersection{
                    i, j, root, val, inUnit
                    });
                if (root > kEps && root < 1.0 - kEps) {
                    splitPoints.push_back(root);
                }
            }
        }
    }

    // Сортування перетинів за значенням кореня q (дає порядок [[0,2,0.375], [0,1,0.451613], [1,2,0.462963]])
    std::sort(report.allIntersections.begin(), report.allIntersections.end(),
        [](const PairIntersection& a, const PairIntersection& b) {
            return a.rootQ < b.rootQ;
        });

    std::sort(splitPoints.begin(), splitPoints.end());
    splitPoints.erase(
        std::unique(splitPoints.begin(), splitPoints.end(),
            [](double a, double b) { return nearlyEqual(a, b); }),
        splitPoints.end()
    );

    // Побудова сегментів верхньої огинаючої на [0, 1]
    for (std::size_t k = 0; k + 1 < splitPoints.size(); ++k) {
        const double left = splitPoints[k];
        const double right = splitPoints[k + 1];
        const double mid = 0.5 * (left + right);

        int bestAlt = 0;
        double bestVal = evalAffine(matrix[0], mid);
        for (int i = 1; i < n; ++i) {
            const double v = evalAffine(matrix[i], mid);
            if (v > bestVal + kEps) {
                bestVal = v;
                bestAlt = i;
            }
        }

        if (!report.upperEnvelope.empty() && report.upperEnvelope.back().leaderAlt == bestAlt) {
            report.upperEnvelope.back().qEnd = right;
        }
        else {
            report.upperEnvelope.push_back(EnvelopeSegment{ left, right, bestAlt });
        }
    }

    return report;
}

// Незалежна чисельна перевірка верхньої огинаючої на сітці з 10000 точок
int independentGridLeader(const std::vector<std::vector<double>>& matrix, double q) {
    int best = 0;
    double bestVal = evalAffine(matrix[0], q);
    for (int i = 1; i < static_cast<int>(matrix.size()); ++i) {
        const double v = evalAffine(matrix[i], q);
        if (v > bestVal) {
            bestVal = v;
            best = i;
        }
    }
    return best;
}

// R5: Аналіз інтервалу q +- 0.1 з обрізанням до [0, 1]
std::pair<double, double> clippedInterval(double qCenter, double delta = 0.1) noexcept {
    const double low = std::clamp(qCenter - delta, 0.0, 1.0);
    const double high = std::clamp(qCenter + delta, 0.0, 1.0);
    return { low, high };
}

void runVerificationTests() {
    const std::vector<std::vector<double>> baseMatrix = {
        { 0.54, 0.82 },
        { 0.88, 0.54 },
        { 0.59, 0.79 }
    };
    const double q = 0.5;

    // 1. R2, R3, R4: Перевірка контрольного виходу та ручних значень
    const AnalysisReport baseReport = analyzeCorpusAnnotation(baseMatrix, q);
    assert((baseReport.leadersAtQ == std::vector<int>{ 1 }));
    assert(baseReport.allIntersections.size() == 3);

    assert(baseReport.allIntersections[0].firstAlt == 0 && baseReport.allIntersections[0].secondAlt == 2);
    assert(nearlyEqual(baseReport.allIntersections[0].rootQ, 0.375));

    assert(baseReport.allIntersections[1].firstAlt == 0 && baseReport.allIntersections[1].secondAlt == 1);
    assert(nearlyEqual(baseReport.allIntersections[1].rootQ, 14.0 / 31.0, 1e-6));

    assert(baseReport.allIntersections[2].firstAlt == 1 && baseReport.allIntersections[2].secondAlt == 2);
    assert(nearlyEqual(baseReport.allIntersections[2].rootQ, 25.0 / 54.0, 1e-6));

    // Звірка ручної таблиці при q = 0.5 та найменшого відриву
    assert(nearlyEqual(baseReport.scoresAtQ[0], 0.68));
    assert(nearlyEqual(baseReport.scoresAtQ[1], 0.71));
    assert(nearlyEqual(baseReport.scoresAtQ[2], 0.69));
    assert(nearlyEqual(baseReport.minMarginAtQ, 0.02));
    assert(baseReport.runnerUpAtQ == 2);

    // Перевірка верхньої огинаючої: [0, 0.375) -> 0, (0.375, 25/54) -> 2, (25/54, 1] -> 1
    assert(baseReport.upperEnvelope.size() == 3);
    assert(baseReport.upperEnvelope[0].leaderAlt == 0);
    assert(baseReport.upperEnvelope[1].leaderAlt == 2);
    assert(baseReport.upperEnvelope[2].leaderAlt == 1);

    // Незалежна сіткова перевірка огинаючої
    for (int step = 0; step <= 10000; ++step) {
        const double testQ = static_cast<double>(step) / 10000.0;
        if (nearlyEqual(testQ, 0.375, 1e-5) || nearlyEqual(testQ, 25.0 / 54.0, 1e-5)) {
            continue;
        }
        const int gridBest = independentGridLeader(baseMatrix, testQ);
        for (const auto& seg : baseReport.upperEnvelope) {
            if (testQ > seg.qStart && testQ < seg.qEnd) {
                assert(gridBest == seg.leaderAlt);
            }
        }
    }

    // 2. R4: Граничний випадок — точна точка перетину q = 25/54 (нічия [1, 2])
    const AnalysisReport tieReport = analyzeCorpusAnnotation(baseMatrix, 25.0 / 54.0);
    assert((tieReport.leadersAtQ == std::vector<int>{ 1, 2 }));
    assert(nearlyEqual(tieReport.minMarginAtQ, 0.0));

    // 3. R4: Помилкові випадки
    bool caughtBadQ = false;
    try {
        (void)analyzeCorpusAnnotation(baseMatrix, 1.2);
    }
    catch (const std::invalid_argument&) {
        caughtBadQ = true;
    }
    assert(caughtBadQ);

    bool caughtBadCell = false;
    try {
        (void)analyzeCorpusAnnotation({ { 1.3, 0.82 }, { 0.88, 0.54 } }, 0.5);
    }
    catch (const std::invalid_argument&) {
        caughtBadCell = true;
    }
    assert(caughtBadCell);

    // 4. R5: Обов'язковий експеримент — зміна виміру [0][0] на 0.66 та інтервал q +- 0.1 з обрізанням
    std::vector<std::vector<double>> reannotatedMatrix = baseMatrix;
    reannotatedMatrix[0][0] = 0.66;

    const AnalysisReport expReport = analyzeCorpusAnnotation(reannotatedMatrix, 0.5);
    assert((expReport.leadersAtQ == std::vector<int>{ 0 }));
    assert(nearlyEqual(expReport.scoresAtQ[0], 0.74));
    assert(nearlyEqual(expReport.minMarginAtQ, 0.03));

    // Верхня огинаюча Моделі B: [0, 0.56) -> 0, (0.56, 1] -> 1
    assert(expReport.upperEnvelope.size() == 2);
    assert(expReport.upperEnvelope[0].leaderAlt == 0);
    assert(nearlyEqual(expReport.upperEnvelope[0].qEnd, 0.56));
    assert(expReport.upperEnvelope[1].leaderAlt == 1);

    // Перевірка обрізання інтервалів q +- 0.1 до [0, 1]
    const auto [lowCenter, highCenter] = clippedInterval(0.5, 0.1);
    assert(nearlyEqual(lowCenter, 0.4) && nearlyEqual(highCenter, 0.6));
    assert((analyzeCorpusAnnotation(reannotatedMatrix, lowCenter).leadersAtQ == std::vector<int>{ 0 }));
    assert((analyzeCorpusAnnotation(reannotatedMatrix, highCenter).leadersAtQ == std::vector<int>{ 1 }));

    const auto [lowEdge, highEdge] = clippedInterval(0.05, 0.1);
    assert(nearlyEqual(lowEdge, 0.0) && nearlyEqual(highEdge, 0.15));
}

int main() {
    setlocale(LC_ALL, "");
    runVerificationTests();

    const std::vector<std::string_view> names = {
        "0 = Волонтери",
        "1 = Експерти",
        "2 = Зразки"
    };

    const std::vector<std::vector<double>> baseMatrix = {
        { 0.54, 0.82 },
        { 0.88, 0.54 },
        { 0.59, 0.79 }
    };
    const double q = 0.5;

    const AnalysisReport resA = analyzeCorpusAnnotation(baseMatrix, q);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== Варіант 12. Розмітка корпусу (Модель A: базова, q = 0.5) ===\n";
    for (int i = 0; i < 3; ++i) {
        std::cout << names[i] << " -> f(" << i << ", 0.5) = " << resA.scoresAtQ[i] << "\n";
    }

    std::cout << "Контрольний вихід: [[";
    for (std::size_t i = 0; i < resA.leadersAtQ.size(); ++i) {
        std::cout << resA.leadersAtQ[i] << (i + 1 < resA.leadersAtQ.size() ? ", " : "");
    }
    std::cout << "], [";
    for (std::size_t i = 0; i < resA.allIntersections.size(); ++i) {
        const auto& pt = resA.allIntersections[i];
        std::cout << "[" << pt.firstAlt << ", " << pt.secondAlt << ", " << pt.rootQ << "]"
            << (i + 1 < resA.allIntersections.size() ? ", " : "");
    }
    std::cout << "]]\n";

    std::cout << "Найменший відрив при q = 0.5: " << resA.minMarginAtQ
        << " (від альтернативи " << resA.runnerUpAtQ << ")\n";

    std::cout << "Верхня огинаюча Моделі A:\n";
    for (const auto& seg : resA.upperEnvelope) {
        std::cout << "  q у [" << seg.qStart << ", " << seg.qEnd << "] -> лідер "
            << names[seg.leaderAlt] << "\n";
    }
    std::cout << "\n";

    // Експеримент: повторна розмітка за згодою анотувальників ([0][0]: 0.54 -> 0.66)
    std::vector<std::vector<double>> matrixB = baseMatrix;
    matrixB[0][0] = 0.66;
    const AnalysisReport resB = analyzeCorpusAnnotation(matrixB, q);
    const auto [qLow, qHigh] = clippedInterval(q, 0.1);

    std::cout << "=== Експеримент (Модель B: згода анотувальників та повторна розмітка) ===\n";
    std::cout << "Точковий результат при q = 0.5: лідер [" << resB.leadersAtQ[0]
        << "] (" << names[resB.leadersAtQ[0]] << "), оцінка = " << resB.scoresAtQ[0]
        << ", відрив = " << resB.minMarginAtQ << "\n";
    std::cout << "Новий поріг перемикання [0, 1]: q = " << resB.upperEnvelope[0].qEnd << "\n";
    std::cout << "Інтервал q +- 0.1 з обрізанням до [0, 1]: [" << qLow << ", " << qHigh << "]\n";
    std::cout << "  На лівій межі q = " << qLow << " -> лідер ["
        << analyzeCorpusAnnotation(matrixB, qLow).leadersAtQ[0] << "]\n";
    std::cout << "  На правій межі q = " << qHigh << " -> лідер ["
        << analyzeCorpusAnnotation(matrixB, qHigh).leadersAtQ[0] << "]\n";

    return 0;
}

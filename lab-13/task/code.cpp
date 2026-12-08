#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <clocale>

struct RiskRegisterEntry {
    int index;
    std::string name;
    std::string cause;
    std::string eventDescription;
    std::string consequence;
    std::string owner;
    std::string trigger;
};

struct RiskEvaluationRow {
    int index;
    double prob;
    double initialImpact;
    double mitigationCost;
    double residualImpact;

    double initialExposure;    // Ціна прийняття E0 = p * I0
    double residualExposure;   // Залишкова експозиція Eres = p * Ires
    double mitigatedTotalCost; // Витрати із заходом Etotal = C + Eres
    double netBenefit;         // Чиста вигода заходу NB = E0 - Etotal
    double maxCostLimit;       // Межа вартості заходу Cmax = p * (I0 - Ires)
    double probThresholdQ;     // Поріг ймовірності q = C / (I0 - Ires)
    bool acceptRecommended;    // true -> Прийняття, false -> Зменшення
};

struct PortfolioSummary {
    std::vector<RiskEvaluationRow> rows;
    std::vector<int> acceptedIndices;
    double totalInitialExposure;
    double acceptedPortfolioPrice;
    double optimalPortfolioCost;
};

constexpr double kEps = 1e-9;

bool nearlyEqual(double a, double b, double eps = kEps) noexcept {
    return std::fabs(a - b) <= eps;
}

std::vector<RiskRegisterEntry> buildGreenhouseRegister() {
    return {
        {
            0,
            "Пропуск",
            "Знос ущільнювачів фрамуг і температурна деформація каркаса",
            "Неконтрольований пропуск холодного зовнішнього повітря вночі",
            "Падіння температури нижче агрономічної норми, втрати врожаю на 31 тис. грн",
            "Агрономка-технологиня захищеного ґрунту",
            "Швидкість падіння температури понад 1.5 град/год при закритих кватирках"
        },
        {
            1,
            "Відмова",
            "Знос циркуляційного насоса або стрибок напруги в силовій мережі",
            "Раптова відмова основного контуру обігріву теплиці",
            "Критичне переохолодження розсади, прямі збитки на 74 тис. грн",
            "Головна інженерка енергогосподарства",
            "Аварійний сигнал зупинки насоса або падіння температури подачі нижче 45 град"
        },
        {
            2,
            "Батарея",
            "Сульфатація пластин і робота акумуляторів при зниженій температурі",
            "Передчасна втрата ємності резервної батареї під час знеструмлення",
            "Зупинка клапанів і датчиків автоматики, збитки на 18 тис. грн",
            "Фахівчиня з електроживлення та автоматики",
            "Падіння напруги під навантаженням нижче 11.4 В або ємності менше 65%"
        }
    };
}

PortfolioSummary evaluateRiskMatrix(const std::vector<std::vector<double>>& matrix) {
    if (matrix.empty()) {
        throw std::invalid_argument("Матриця ризиків не може бути порожньою");
    }

    PortfolioSummary summary{};
    summary.totalInitialExposure = 0.0;
    summary.acceptedPortfolioPrice = 0.0;
    summary.optimalPortfolioCost = 0.0;

    for (int i = 0; i < static_cast<int>(matrix.size()); ++i) {
        if (matrix[i].size() != 4) {
            throw std::invalid_argument("Кожен рядок матриці має містити 4 значення: [p%, I0, C, Ires]");
        }

        const double probPct = matrix[i][0];
        const double initImpact = matrix[i][1];
        const double mitCost = matrix[i][2];
        const double resImpact = matrix[i][3];

        if (probPct < 0.0 || probPct > 100.0 || std::isnan(probPct)) {
            throw std::invalid_argument("Ймовірність ризику має бути в межах [0, 100]%");
        }
        if (initImpact < 0.0 || mitCost < 0.0 || resImpact < 0.0 || resImpact > initImpact) {
            throw std::invalid_argument("Некоректні фінансові параметри ризику (0 <= Ires <= I0, C >= 0)");
        }

        const double p = probPct / 100.0;
        const double e0 = p * initImpact;
        const double eRes = p * resImpact;
        const double eTotal = mitCost + eRes;
        const double netBenefit = e0 - eTotal;

        const double impactReduction = initImpact - resImpact;
        const double cMax = p * impactReduction;
        const double qThresh = (impactReduction > kEps) ? (mitCost / impactReduction) : 1e9;

        // Якщо чиста вигода заходу не перевищує 0, оптимальною реакцією є Прийняття
        const bool accept = (netBenefit <= kEps);

        summary.rows.push_back(RiskEvaluationRow{
            i,
            p,
            initImpact,
            mitCost,
            resImpact,
            e0,
            eRes,
            eTotal,
            netBenefit,
            cMax,
            qThresh,
            accept
            });

        summary.totalInitialExposure += e0;
        if (accept) {
            summary.acceptedIndices.push_back(i);
            summary.acceptedPortfolioPrice += e0;
            summary.optimalPortfolioCost += e0;
        }
        else {
            summary.optimalPortfolioCost += eTotal;
        }
    }

    return summary;
}

// Незалежна перевірка через критерій чистої вигоди зменшення ризику
std::vector<int> independentAcceptedCheck(const std::vector<std::vector<double>>& matrix) {
    std::vector<int> accepted;
    for (int i = 0; i < static_cast<int>(matrix.size()); ++i) {
        const double p = matrix[i][0] / 100.0;
        const double deltaImpact = matrix[i][1] - matrix[i][3];
        const double cost = matrix[i][2];
        const double reductionBenefit = p * deltaImpact;
        if (cost >= reductionBenefit - kEps) {
            accepted.push_back(i);
        }
    }
    return accepted;
}

void printIntVector(const std::vector<int>& values) {
    std::cout << "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::cout << values[i] << (i + 1 < values.size() ? ", " : "");
    }
    std::cout << "]";
}

void runAutomatedTests() {
    const std::vector<std::vector<double>> baseMatrix = {
        { 25.0, 31.0,  8.0, 1.0 },
        { 14.0, 74.0,  8.0, 5.0 },
        { 42.0, 18.0, 23.0, 3.0 }
    };

    // 1. R3 & R4: Контрольний вихід [0, 2] та звірка ручних розрахунків
    const PortfolioSummary baseRes = evaluateRiskMatrix(baseMatrix);
    assert((baseRes.acceptedIndices == std::vector<int>{ 0, 2 }));
    assert((independentAcceptedCheck(baseMatrix) == baseRes.acceptedIndices));

    assert(nearlyEqual(baseRes.rows[0].initialExposure, 7.75));
    assert(nearlyEqual(baseRes.rows[0].mitigatedTotalCost, 8.25));
    assert(nearlyEqual(baseRes.rows[0].maxCostLimit, 7.50));
    assert(nearlyEqual(baseRes.rows[0].probThresholdQ, 8.0 / 30.0));

    assert(nearlyEqual(baseRes.rows[1].initialExposure, 10.36));
    assert(nearlyEqual(baseRes.rows[1].mitigatedTotalCost, 8.70));
    assert(nearlyEqual(baseRes.rows[1].maxCostLimit, 9.66));
    assert(nearlyEqual(baseRes.rows[1].probThresholdQ, 8.0 / 69.0));

    assert(nearlyEqual(baseRes.rows[2].initialExposure, 7.56));
    assert(nearlyEqual(baseRes.rows[2].mitigatedTotalCost, 24.26));
    assert(nearlyEqual(baseRes.rows[2].maxCostLimit, 6.30));
    assert(nearlyEqual(baseRes.rows[2].probThresholdQ, 23.0 / 15.0));

    assert(nearlyEqual(baseRes.acceptedPortfolioPrice, 15.31));
    assert(nearlyEqual(baseRes.optimalPortfolioCost, 24.01));

    // 2. R4: Граничний випадок — точка байдужості q = 8/30 (26.6667%) для ризику 0
    std::vector<std::vector<double>> thresholdMatrix = baseMatrix;
    thresholdMatrix[0][0] = (8.0 / 30.0) * 100.0;
    const PortfolioSummary thresholdRes = evaluateRiskMatrix(thresholdMatrix);
    assert(nearlyEqual(thresholdRes.rows[0].netBenefit, 0.0));
    assert(thresholdRes.rows[0].acceptRecommended);

    // 3. R4: Помилкові випадки
    bool caughtBadProb = false;
    try {
        (void)evaluateRiskMatrix({ { -5.0, 31.0, 8.0, 1.0 } });
    }
    catch (const std::invalid_argument&) {
        caughtBadProb = true;
    }
    assert(caughtBadProb);

    bool caughtBadImpact = false;
    try {
        (void)evaluateRiskMatrix({ { 25.0, 31.0, 8.0, 40.0 } });
    }
    catch (const std::invalid_argument&) {
        caughtBadImpact = true;
    }
    assert(caughtBadImpact);

    // 4. R5: Обов'язковий експеримент — оновлення сценарію при морозі (q = 40% > 26.67%)
    std::vector<std::vector<double>> frostMatrix = baseMatrix;
    frostMatrix[0][0] = 40.0;
    const PortfolioSummary frostRes = evaluateRiskMatrix(frostMatrix);
    assert((frostRes.acceptedIndices == std::vector<int>{ 2 }));
    assert(!frostRes.rows[0].acceptRecommended);
    assert(nearlyEqual(frostRes.rows[0].initialExposure, 12.40));
    assert(nearlyEqual(frostRes.rows[0].mitigatedTotalCost, 8.40));
    assert(nearlyEqual(frostRes.rows[0].netBenefit, 4.00));
    assert(nearlyEqual(frostRes.acceptedPortfolioPrice, 7.56));
}

int main() {
    setlocale(LC_ALL, "");
    runAutomatedTests();

    const std::vector<RiskRegisterEntry> reg = buildGreenhouseRegister();
    const std::vector<std::vector<double>> baseMatrix = {
        { 25.0, 31.0,  8.0, 1.0 },
        { 14.0, 74.0,  8.0, 5.0 },
        { 42.0, 18.0, 23.0, 3.0 }
    };

    const PortfolioSummary resA = evaluateRiskMatrix(baseMatrix);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Варіант 12. Теплиця (Модель A: базовий сценарій) ===\n";
    for (std::size_t i = 0; i < resA.rows.size(); ++i) {
        const auto& r = resA.rows[i];
        std::cout << reg[i].index << " = " << reg[i].name
            << " | E0 (прийняття) = " << r.initialExposure
            << " | Etotal (захід) = " << r.mitigatedTotalCost
            << " | Cmax = " << r.maxCostLimit
            << " | поріг q = " << (r.probThresholdQ * 100.0) << "%"
            << " -> " << (r.acceptRecommended ? "Прийняття" : "Зменшення") << "\n";
    }

    std::cout << "Контрольний вихід (прийняті ризики): ";
    printIntVector(resA.acceptedIndices);
    std::cout << "\nЦіна прийняття обраних ризиків = " << resA.acceptedPortfolioPrice
        << " тис. грн (повна без заходів = " << resA.totalInitialExposure << " тис. грн)\n\n";

    // Експеримент: оновлення сценарію при морозі (q = 40% для ризику 0)
    std::vector<std::vector<double>> frostMatrix = baseMatrix;
    frostMatrix[0][0] = 40.0;
    const PortfolioSummary resB = evaluateRiskMatrix(frostMatrix);

    std::cout << "=== Експеримент (Модель B: оновлення сценарію при морозі, q0 = 40%) ===\n";
    std::cout << "Поріг переходу для ризику 0 (Пропуск): q = "
        << (resA.rows[0].probThresholdQ * 100.0) << "% (8 / 30)\n";
    std::cout << "Новий контрольний вихід: ";
    printIntVector(resB.acceptedIndices);
    std::cout << "\nРизик 0 (Пропуск): E0 = " << resB.rows[0].initialExposure
        << ", Etotal = " << resB.rows[0].mitigatedTotalCost
        << ", чиста вигода заходу = +" << resB.rows[0].netBenefit << " тис. грн\n";

    return 0;
}

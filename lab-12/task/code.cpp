#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <clocale>

struct RentalParams {
    double priorHigh;
    double payoffHigh;
    double payoffLow;
    double payoffSafe;
    double testCost;
    double probSig0GivenHigh;
    double probSig0GivenLow;
};

struct SignalBranchStats {
    int signalIndex;
    double jointHigh;
    double jointLow;
    double marginalSignal;
    double posteriorHigh;
    double posteriorLow;
    double grossEvSafe;
    double grossEvRisk;
    int bestActionAfterSignal; // 0 = Базова, 1 = Розширена
    double bestGrossEv;
};

struct TreeEvaluation {
    std::array<double, 3> rootExpectedValues;
    int optimalRootChoice;
    std::array<SignalBranchStats, 2> branches;
    double evsi;
    double engs;
};

struct PriorThresholds {
    double pSig0Switch;
    double pLowSwitch2To0;
    double pHighSwitch2To1;
};

constexpr double kEps = 1e-9;

bool nearlyEqual(double a, double b, double eps = kEps) noexcept {
    return std::fabs(a - b) <= eps;
}

void validateInputs(const RentalParams& p, const std::vector<std::vector<int>>& signalMatrix) {
    if (signalMatrix.size() != 2 || signalMatrix[0] != std::vector<int>{ 0 } ||
        signalMatrix[1] != std::vector<int>{ 1 }) {
        throw std::invalid_argument("Некоректна матриця сигналів: очікується [[0], [1]]");
    }
    if (p.priorHigh < 0.0 || p.priorHigh > 1.0 || std::isnan(p.priorHigh)) {
        throw std::invalid_argument("Апріорна ймовірність p має належати [0, 1]");
    }
    if (p.probSig0GivenHigh < 0.0 || p.probSig0GivenHigh > 1.0 ||
        p.probSig0GivenLow < 0.0 || p.probSig0GivenLow > 1.0) {
        throw std::invalid_argument("Умовні ймовірності сигналів мають належати [0, 1]");
    }
    if (p.testCost < 0.0) {
        throw std::invalid_argument("Вартість дослідження не може бути від'ємною");
    }
}

// R3: Згортання дерева рішень (зворотна індукція) незалежно від повного перебору політик
TreeEvaluation foldDecisionTree(
    const RentalParams& p,
    const std::vector<std::vector<int>>& signalMatrix) {
    validateInputs(p, signalMatrix);

    const double priorLow = 1.0 - p.priorHigh;

    const double ev0 = p.payoffSafe;
    const double ev1 = p.priorHigh * p.payoffHigh + priorLow * p.payoffLow;

    const std::array<double, 2> likeHigh = {
        p.probSig0GivenHigh,
        1.0 - p.probSig0GivenHigh
    };
    const std::array<double, 2> likeLow = {
        p.probSig0GivenLow,
        1.0 - p.probSig0GivenLow
    };

    std::array<SignalBranchStats, 2> branches{};
    double grossEvWithTest = 0.0;

    for (int s = 0; s < 2; ++s) {
        const int sigIdx = signalMatrix[s][0];
        const double jointH = p.priorHigh * likeHigh[sigIdx];
        const double jointL = priorLow * likeLow[sigIdx];
        const double marginal = jointH + jointL;

        double postH = 0.0;
        double postL = 0.0;
        double grossSafe = p.payoffSafe;
        double grossRisk = p.payoffSafe;

        if (marginal > kEps) {
            postH = jointH / marginal;
            postL = jointL / marginal;
            grossRisk = postH * p.payoffHigh + postL * p.payoffLow;
        }

        const int bestAction = (grossRisk > grossSafe + kEps) ? 1 : 0;
        const double bestGross = (bestAction == 1) ? grossRisk : grossSafe;

        branches[s] = SignalBranchStats{
            sigIdx,
            jointH,
            jointL,
            marginal,
            postH,
            postL,
            grossSafe,
            grossRisk,
            bestAction,
            bestGross
        };

        grossEvWithTest += marginal * bestGross;
    }

    const double ev2 = grossEvWithTest - p.testCost;
    const std::array<double, 3> rootValues = { ev0, ev1, ev2 };

    int bestRoot = 0;
    for (int i = 1; i < 3; ++i) {
        if (rootValues[i] > rootValues[bestRoot] + kEps) {
            bestRoot = i;
        }
    }

    const double bestWithoutTest = std::max(ev0, ev1);
    const double evsi = grossEvWithTest - bestWithoutTest;
    const double engs = ev2 - bestWithoutTest;

    return TreeEvaluation{
        rootValues,
        bestRoot,
        branches,
        evsi,
        engs
    };
}

// Незалежна перевірка через повний перебір усіх 4 чистих політик (actionSig0, actionSig1)
double evaluateBestPolicyByEnumeration(const RentalParams& p) {
    const double priorLow = 1.0 - p.priorHigh;
    const double j0H = p.priorHigh * p.probSig0GivenHigh;
    const double j0L = priorLow * p.probSig0GivenLow;
    const double j1H = p.priorHigh * (1.0 - p.probSig0GivenHigh);
    const double j1L = priorLow * (1.0 - p.probSig0GivenLow);

    double bestPolicyEv = -1e18;
    for (int act0 = 0; act0 <= 1; ++act0) {
        for (int act1 = 0; act1 <= 1; ++act1) {
            const double val0 = (act0 == 0)
                ? (j0H + j0L) * p.payoffSafe
                : (j0H * p.payoffHigh + j0L * p.payoffLow);
            const double val1 = (act1 == 0)
                ? (j1H + j1L) * p.payoffSafe
                : (j1H * p.payoffHigh + j1L * p.payoffLow);
            const double netEv = val0 + val1 - p.testCost;
            bestPolicyEv = std::max(bestPolicyEv, netEv);
        }
    }
    return bestPolicyEv;
}

// R5: Аналітичне обчислення меж зміни гілок за параметром p
PriorThresholds computePriorThresholds(const RentalParams& p) {
    const double tpr = p.probSig0GivenHigh;
    const double fpr = p.probSig0GivenLow;

    // Поріг, де після Сигналу 0 вигідніше ризикувати
    const double numSig0 = fpr * (p.payoffSafe - p.payoffLow);
    const double denSig0 = tpr * (p.payoffHigh - p.payoffSafe) + fpr * (p.payoffSafe - p.payoffLow);
    const double pSig0 = numSig0 / denSig0;

    // EV(2, p) = slope2 * p + intercept2
    const double slope2 = tpr * (p.payoffHigh - p.payoffSafe) - fpr * (p.payoffSafe - p.payoffLow);
    const double intercept2 = p.payoffSafe - fpr * (p.payoffSafe - p.payoffLow) - p.testCost;

    // Поріг переходу [2] <-> [0] при слабкому prior: slope2 * p + intercept2 = payoffSafe
    const double pLow = (p.payoffSafe - intercept2) / slope2;

    // Поріг переходу [2] <-> [1] при сильному prior: slope2 * p + intercept2 = payoffLow + (payoffHigh - payoffLow)*p
    const double slope1 = p.payoffHigh - p.payoffLow;
    const double pHigh = (intercept2 - p.payoffLow) / (slope1 - slope2);

    return PriorThresholds{ pSig0, pLow, pHigh };
}

void runVerificationTests() {
    const std::vector<std::vector<int>> signals = { { 0 }, { 1 } };
    const RentalParams baseParams{ 0.33, 55.0, -18.0, 10.0, 3.0, 0.86, 0.22 };

    // 1. R2, R3, R4: Контрольний вихід [[10, 6.09, 15.6438], [2]] та ручна звірка
    const TreeEvaluation baseEval = foldDecisionTree(baseParams, signals);
    assert(nearlyEqual(baseEval.rootExpectedValues[0], 10.0));
    assert(nearlyEqual(baseEval.rootExpectedValues[1], 6.09));
    assert(nearlyEqual(baseEval.rootExpectedValues[2], 15.6438));
    assert(baseEval.optimalRootChoice == 2);

    // Звірка вузлів сигналів
    assert(nearlyEqual(baseEval.branches[0].marginalSignal, 0.4312));
    assert(nearlyEqual(baseEval.branches[1].marginalSignal, 0.5688));
    assert(baseEval.branches[0].bestActionAfterSignal == 1);
    assert(baseEval.branches[1].bestActionAfterSignal == 0);

    // Незалежна перевірка через повний перебір 4 політик
    const double enumBest = evaluateBestPolicyByEnumeration(baseParams);
    assert(nearlyEqual(enumBest, baseEval.rootExpectedValues[2]));

    // 2. R5: Обов'язковий експеримент — визначення межі зміни гілки при слабкому prior
    const PriorThresholds thresholds = computePriorThresholds(baseParams);
    assert(nearlyEqual(thresholds.pLowSwitch2To0, 458.0 / 2243.0));
    assert(nearlyEqual(thresholds.pSig0Switch, 308.0 / 2243.0));
    assert(nearlyEqual(thresholds.pHighSwitch2To1, 314.0 / 469.0));

    // Перевірка при слабкому prior p = 0.15 (< 0.204191): гілка змінюється на [0]
    RentalParams weakPriorParams = baseParams;
    weakPriorParams.priorHigh = 0.15;
    const TreeEvaluation weakEval = foldDecisionTree(weakPriorParams, signals);
    assert(weakEval.optimalRootChoice == 0);
    assert(nearlyEqual(weakEval.rootExpectedValues[0], 10.0));
    assert(nearlyEqual(weakEval.rootExpectedValues[1], -7.05));
    assert(nearlyEqual(weakEval.rootExpectedValues[2], 7.5690));

    // 3. R4: Граничні випадки (точний поріг pLow, p = 0.0, p = 1.0)
    RentalParams boundaryParams = baseParams;
    boundaryParams.priorHigh = thresholds.pLowSwitch2To0;
    const TreeEvaluation boundaryEval = foldDecisionTree(boundaryParams, signals);
    assert(nearlyEqual(boundaryEval.rootExpectedValues[0], 10.0));
    assert(nearlyEqual(boundaryEval.rootExpectedValues[2], 10.0));

    RentalParams zeroPrior = baseParams;
    zeroPrior.priorHigh = 0.0;
    assert(foldDecisionTree(zeroPrior, signals).optimalRootChoice == 0);

    RentalParams onePrior = baseParams;
    onePrior.priorHigh = 1.0;
    assert(foldDecisionTree(onePrior, signals).optimalRootChoice == 1);

    // 4. R4: Помилкові випадки
    bool caughtInvalidPrior = false;
    try {
        RentalParams bad = baseParams;
        bad.priorHigh = -0.1;
        (void)foldDecisionTree(bad, signals);
    }
    catch (const std::invalid_argument&) {
        caughtInvalidPrior = true;
    }
    assert(caughtInvalidPrior);

    bool caughtInvalidCost = false;
    try {
        RentalParams bad = baseParams;
        bad.testCost = -2.0;
        (void)foldDecisionTree(bad, signals);
    }
    catch (const std::invalid_argument&) {
        caughtInvalidCost = true;
    }
    assert(caughtInvalidCost);
}

int main() {
    setlocale(LC_ALL, "");
    runVerificationTests();

    const std::vector<std::vector<int>> signals = { { 0 }, { 1 } };
    const RentalParams baseParams{ 0.33, 55.0, -18.0, 10.0, 3.0, 0.86, 0.22 };

    const TreeEvaluation resA = foldDecisionTree(baseParams, signals);
    const PriorThresholds thresh = computePriorThresholds(baseParams);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== Варіант 12. Студійна оренда (Модель A: p = 0.33) ===\n";
    for (const auto& br : resA.branches) {
        std::cout << "Сигнал " << br.signalIndex
            << ": P(Sig) = " << br.marginalSignal
            << ", P(S1|Sig) = " << br.posteriorHigh
            << ", P(S0|Sig) = " << br.posteriorLow
            << " -> оптимальна дія = " << (br.bestActionAfterSignal == 1 ? "Розширена (A1)" : "Базова (A0)")
            << " (очікуваний виграш без ціни тесту = " << br.bestGrossEv << ")\n";
    }

    std::cout << "Контрольний вихід: [["
        << resA.rootExpectedValues[0] << ", "
        << resA.rootExpectedValues[1] << ", "
        << resA.rootExpectedValues[2] << "], ["
        << resA.optimalRootChoice << "]]\n";
    std::cout << "EVSI = " << resA.evsi << ", ENGS = " << resA.engs << "\n\n";

    // Експеримент: слабкий prior
    RentalParams weakParams = baseParams;
    weakParams.priorHigh = 0.15;
    const TreeEvaluation resB = foldDecisionTree(weakParams, signals);

    std::cout << "=== Експеримент (Модель B: слабкий prior p = 0.15) ===\n";
    std::cout << "Межа зміни гілки вибору (pLow): " << thresh.pLowSwitch2To0
        << " (458 / 2243)\n";
    std::cout << "Вихід при p = 0.15: [["
        << resB.rootExpectedValues[0] << ", "
        << resB.rootExpectedValues[1] << ", "
        << resB.rootExpectedValues[2] << "], ["
        << resB.optimalRootChoice << "]] -> обрано гілку [0] Базова оренда без тесту\n";

    return 0;
}

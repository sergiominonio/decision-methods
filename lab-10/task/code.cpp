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

constexpr double EPS = 1e-6;
constexpr double CRITICAL_THRESHOLD = 15.0;

struct AlternativeRiskStats {
    int index;
    std::string name;
    double ev;
    double variance;
    double std_dev;
    double tail_loss_prob;
    double min_payoff;
};

struct RiskDecisionResult {
    std::vector<AlternativeRiskStats> stats;
    std::vector<int> best_ev_indices;
    double max_ev;
    double ev_with_perfect_info;
    double evpi;
};

// R1–R2. Валідація матриці виграшів та дискретного розподілу ймовірностей (PMF)
void validateRiskInput(const std::vector<std::vector<double>>& payoffs,
    const std::vector<double>& probs) {
    if (payoffs.empty() || probs.empty()) {
        throw std::invalid_argument("Помилка R1: матриця виграшів або вектор ймовірностей порожні.");
    }
    double prob_sum = 0.0;
    for (double p : probs) {
        if (p < -EPS || p > 1.0 + EPS) {
            throw std::invalid_argument("Помилка R1: ймовірність має бути в межах [0, 1].");
        }
        prob_sum += p;
    }
    if (std::abs(prob_sum - 1.0) > EPS) {
        throw std::invalid_argument("Помилка R1: сума ймовірностей PMF не дорівнює 1.0.");
    }

    std::size_t n_states = probs.size();
    for (std::size_t i = 0; i < payoffs.size(); ++i) {
        if (payoffs[i].size() != n_states) {
            throw std::invalid_argument("Помилка R1: кількість станів у рядку " + std::to_string(i) + " не збігається з PMF.");
        }
    }
}

// R3. Розрахунок EV, дисперсії, шансу порогової втрати та інформаційної межі EVPI
RiskDecisionResult analyzeRiskDecision(const std::vector<std::string>& names,
    const std::vector<std::vector<double>>& payoffs,
    const std::vector<double>& probs,
    double loss_threshold) {
    validateRiskInput(payoffs, probs);

    std::size_t n_alts = payoffs.size();
    std::size_t n_states = probs.size();

    RiskDecisionResult res;
    res.stats.resize(n_alts);
    res.max_ev = -1e18;

    for (std::size_t i = 0; i < n_alts; ++i) {
        double ev = 0.0;
        double tail_prob = 0.0;
        double min_val = payoffs[i][0];

        for (std::size_t j = 0; j < n_states; ++j) {
            ev += probs[j] * payoffs[i][j];
            if (payoffs[i][j] < loss_threshold - EPS) {
                tail_prob += probs[j];
            }
            min_val = std::min(min_val, payoffs[i][j]);
        }

        double var = 0.0;
        for (std::size_t j = 0; j < n_states; ++j) {
            double diff = payoffs[i][j] - ev;
            var += probs[j] * diff * diff;
        }

        res.stats[i].index = static_cast<int>(i);
        res.stats[i].name = (i < names.size()) ? names[i] : ("Варіант_" + std::to_string(i));
        res.stats[i].ev = ev;
        res.stats[i].variance = var;
        res.stats[i].std_dev = std::sqrt(std::max(0.0, var));
        res.stats[i].tail_loss_prob = tail_prob;
        res.stats[i].min_payoff = min_val;

        res.max_ev = std::max(res.max_ev, ev);
    }

    for (std::size_t i = 0; i < n_alts; ++i) {
        if (std::abs(res.stats[i].ev - res.max_ev) <= EPS) {
            res.best_ev_indices.push_back(static_cast<int>(i));
        }
    }

    // Розрахунок EVwPI та EVPI
    res.ev_with_perfect_info = 0.0;
    for (std::size_t j = 0; j < n_states; ++j) {
        double col_max = payoffs[0][j];
        for (std::size_t i = 1; i < n_alts; ++i) {
            col_max = std::max(col_max, payoffs[i][j]);
        }
        res.ev_with_perfect_info += probs[j] * col_max;
    }
    res.evpi = std::max(0.0, res.ev_with_perfect_info - res.max_ev);

    return res;
}

void printRiskReport(const std::string& title, const RiskDecisionResult& res) {
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== " << title << " ===\n";
    for (const auto& s : res.stats) {
        std::cout << "[" << s.index << "] " << std::left << std::setw(10) << s.name
            << " | EV = " << std::setw(7) << s.ev
            << " | Var = " << std::setw(8) << s.variance
            << " | SD = " << std::setw(7) << s.std_dev
            << " | P(X < " << std::setprecision(0) << CRITICAL_THRESHOLD << ") = "
            << std::setprecision(1) << (s.tail_loss_prob * 100.0) << "%"
            << " | Min = " << std::setprecision(1) << s.min_payoff << "\n"
            << std::setprecision(4);
    }

    std::cout << "EVwPI = " << res.ev_with_perfect_info
        << " | EVPI = " << res.evpi << "\n";
    std::cout << "Контрольний вихід: [[";
    for (std::size_t i = 0; i < res.best_ev_indices.size(); ++i) {
        std::cout << res.best_ev_indices[i] << (i + 1 < res.best_ev_indices.size() ? ", " : "");
    }
    std::cout << "], " << std::setprecision(1) << res.evpi << "]\n\n";
}

void runTests() {
    std::vector<std::string> names = { "Договір", "Години", "Змішана" };
    std::vector<std::vector<double>> payoffs = {
        {20.0, 20.0, 20.0},
        {6.0, 24.0, 39.0},
        {13.0, 22.0, 31.0}
    };
    std::vector<double> probs = { 0.4, 0.4, 0.2 };

    // Тест R1–R3: базовий розрахунок і контрольний вихід [[2], 5.2]
    auto base = analyzeRiskDecision(names, payoffs, probs, CRITICAL_THRESHOLD);
    assert((base.best_ev_indices == std::vector<int>{2}));
    assert(std::abs(base.stats[0].ev - 20.0) < EPS && std::abs(base.stats[0].variance - 0.0) < EPS);
    assert(std::abs(base.stats[1].ev - 19.8) < EPS && std::abs(base.stats[1].variance - 156.96) < EPS);
    assert(std::abs(base.stats[2].ev - 20.2) < EPS && std::abs(base.stats[2].variance - 45.36) < EPS);
    assert(std::abs(base.evpi - 5.2) < EPS);

    // Тест R5: експеримент зміни ймовірності пікового сценарію p2 з фіксованою пропорцією решти (1:1)
    auto make_probs = [](double p2) {
        double rem = 0.5 * (1.0 - p2);
        return std::vector<double>{rem, rem, p2};
        };

    // При p2 = 0.15 (< 5/27) перемагає Договір [0]
    auto low_peak = analyzeRiskDecision(names, payoffs, make_probs(0.15), CRITICAL_THRESHOLD);
    assert((low_peak.best_ev_indices == std::vector<int>{0}));

    // При p2 = 0.30 (> 5/21) перемагає Години [1]
    auto high_peak = analyzeRiskDecision(names, payoffs, make_probs(0.30), CRITICAL_THRESHOLD);
    assert((high_peak.best_ev_indices == std::vector<int>{1}));
    assert(std::abs(high_peak.evpi - 4.9) < EPS);

    // Перевірка аналітичних меж p2 = 5/27 та p2 = 5/21
    assert((analyzeRiskDecision(names, payoffs, make_probs(0.185), CRITICAL_THRESHOLD).best_ev_indices == std::vector<int>{0}));
    assert((analyzeRiskDecision(names, payoffs, make_probs(0.186), CRITICAL_THRESHOLD).best_ev_indices == std::vector<int>{2}));
    assert((analyzeRiskDecision(names, payoffs, make_probs(0.238), CRITICAL_THRESHOLD).best_ev_indices == std::vector<int>{2}));
    assert((analyzeRiskDecision(names, payoffs, make_probs(0.239), CRITICAL_THRESHOLD).best_ev_indices == std::vector<int>{1}));

    // Тест R4: граничний випадок p = [0, 0, 1] (EVPI = 0, лідер [1])
    auto det_peak = analyzeRiskDecision(names, payoffs, { 0.0, 0.0, 1.0 }, CRITICAL_THRESHOLD);
    assert((det_peak.best_ev_indices == std::vector<int>{1}));
    assert(std::abs(det_peak.evpi - 0.0) < EPS);

    // Тест R4: помилковий PMF (сума != 1.0)
    bool caught = false;
    try {
        analyzeRiskDecision(names, payoffs, { 0.4, 0.4, 0.3 }, CRITICAL_THRESHOLD);
    }
    catch (const std::invalid_argument&) {
        caught = true;
    }
    assert(caught);
}

int main() {
    setlocale(LC_ALL, "");

    runTests();

    std::vector<std::string> names = { "Договір", "Години", "Змішана" };
    std::vector<std::vector<double>> payoffs = {
        {20.0, 20.0, 20.0},
        {6.0, 24.0, 39.0},
        {13.0, 22.0, 31.0}
    };

    // 1. Базовий розрахунок для параметрів [0.4, 0.4, 0.2]
    auto base = analyzeRiskDecision(names, payoffs, { 0.4, 0.4, 0.2 }, CRITICAL_THRESHOLD);
    printRiskReport("Базовий розрахунок в умовах ризику (Варіант 12)", base);

    // 2. Експеримент R5: зростання ймовірності пікової ціни доставки до 0.30 ([0.35, 0.35, 0.30])
    auto exp_high = analyzeRiskDecision(names, payoffs, { 0.35, 0.35, 0.30 }, CRITICAL_THRESHOLD);
    printRiskReport("Експеримент R5 (пікова ціна доставки p2 = 0.30)", exp_high);

    return 0;
}

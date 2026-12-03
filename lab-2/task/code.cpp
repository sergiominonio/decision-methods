#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <iomanip>
#include <clocale>

struct Alternative {
    int id;
    std::string name;
    std::vector<int> values; // [вартість, якість, час]
};

struct EvalResult {
    int id;
    std::string name;
    std::vector<int> slacks;
    bool feasible;
    std::string minChangeNote;
};

// Перевірка коректності вхідних даних (для R4)
void validateInput(const std::vector<Alternative>& alternatives, const std::vector<int>& thresholds) {
    if (alternatives.empty() || thresholds.size() != 3) {
        throw std::invalid_argument("Помилка: порожня таблиця або некоректна кількість параметрів.");
    }
    for (int t : thresholds) {
        if (t < 0) {
            throw std::invalid_argument("Помилка: пороги не можуть бути від'ємними.");
        }
    }
    for (const auto& alt : alternatives) {
        if (alt.values.size() != 3) {
            throw std::invalid_argument("Помилка: рядок " + std::to_string(alt.id) + " має не 3 параметри.");
        }
        for (int v : alt.values) {
            if (v < 0) {
                throw std::invalid_argument("Помилка: від'ємне значення у рядку " + std::to_string(alt.id));
            }
        }
    }
}

// Обчислення запасів і мінімальних змін (R2, R3)
std::vector<EvalResult> evaluateMorphology(
    const std::vector<Alternative>& alternatives,
    const std::vector<int>& thresholds,
    int reannotationTimePenalty = 0 // для експерименту R5
) {
    validateInput(alternatives, thresholds);
    std::vector<EvalResult> results;

    for (const auto& alt : alternatives) {
        int cost = alt.values[0];
        int quality = alt.values[1];
        int time = alt.values[2] + reannotationTimePenalty;

        int s0 = thresholds[0] - cost;    // cost <= T0
        int s1 = quality - thresholds[1]; // quality >= T1
        int s2 = thresholds[2] - time;    // time <= T2

        bool ok = (s0 >= 0) && (s1 >= 0) && (s2 >= 0);
        std::string note;

        if (ok) {
            note = "Допустимий";
        }
        else {
            if (s0 < 0) note += "вартість " + std::to_string(s0) + "; ";
            if (s1 < 0) note += "якість +" + std::to_string(-s1) + "; ";
            if (s2 < 0) note += "час " + std::to_string(s2) + "; ";
        }

        results.push_back({ alt.id, alt.name, {s0, s1, s2}, ok, note });
    }
    return results;
}

void printResults(const std::string& title, const std::vector<EvalResult>& results) {
    std::cout << "=== " << title << " ===\n";
    std::vector<int> validIds;
    for (const auto& r : results) {
        std::cout << r.id << " (" << r.name << "): запаси ["
            << r.slacks[0] << ", " << r.slacks[1] << ", " << r.slacks[2] << "] -> "
            << r.minChangeNote << "\n";
        if (r.feasible) validIds.push_back(r.id);
    }
    std::cout << "Допустимі індекси: [";
    for (size_t i = 0; i < validIds.size(); ++i) {
        std::cout << validIds[i] << (i + 1 < validIds.size() ? ", " : "");
    }
    std::cout << "]\n\n";
}

int main() {
    setlocale(LC_ALL, "");

    std::vector<Alternative> data = {
        {0, "Волонтери", {18, 69, 7}},
        {1, "Експерти",  {45, 95, 16}},
        {2, "Зразки",    {27, 86, 11}},
        {3, "Команда",   {31, 91, 13}}
    };
    std::vector<int> T = { 33, 80, 12 };

    // 1. Базовий розрахунок (R1-R3)
    printResults("Базовий розрахунок T = [33, 80, 12]", evaluateMorphology(data, T));

    // 2. Експеримент R5: повторна розмітка (+1 до часу)
    printResults("Експеримент: повторна розмітка (+1 день)", evaluateMorphology(data, T, 1));

    // 3. Перевірка чутливості T-1 та T+1 (R5)
    printResults("Перевірка T - 1 = [32, 79, 11]", evaluateMorphology(data, { 32, 79, 11 }));
    printResults("Перевірка T + 1 = [34, 81, 13]", evaluateMorphology(data, { 34, 81, 13 }));

    // 4. Автотести (R4): граничний та помилковий випадки
    auto borderRes = evaluateMorphology({ {99, "Межа", {33, 80, 12}} }, T);
    std::cout << "Тест граничного випадку [33, 80, 12]: "
        << (borderRes[0].feasible ? "PASS (допустимий)" : "FAIL") << "\n";

    try {
        evaluateMorphology({ {100, "Помилка", {-1, 80, 12}} }, T);
    }
    catch (const std::invalid_argument& e) {
        std::cout << "Тест помилкового входу: PASS (" << e.what() << ")\n";
    }

    return 0;
}

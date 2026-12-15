# Sprawozdanie z projektu — Badania Operacyjne II

**Temat:** Symulacja, testy oraz badania eksperymentalne Algorytmu Ewolucyjnego (AE) do wielokryterialnej optymalizacji rozmieszczenia opraw oświetleniowych na hali produkcyjnej  
**Przedmiot:** Badania Operacyjne II — Laboratorium (I st., III rok, Automatyka i Robotyka, AGH w Krakowie)  
**Repozytorium / pakiet:** `BO2-EA-project` (`lighting_ea`, Python 3.12)

---

## 1. Model zagadnienia

### 1.1. Opis słowny problemu
Rozważany problem polega na jednoczesnym wyznaczeniu **rozmieszczenia przestrzennego**, **doboru typu** oraz **ciągłego poziomu ściemniania** opraw oświetleniowych LED na hali produkcyjnej podzielonej na strefy funkcjonalne (np. montaż precyzyjny, ciągi produkcyjne, magazyn). Celem optymalizacji jest minimalizacja ważonej sumy kosztów inwestycyjnych (CAPEX), kosztów zużycia energii elektrycznej w zadanym horyzoncie eksploatacji (OPEX) oraz nierównomierności oświetlenia, przy zachowaniu norm fotometrycznych w każdym punkcie pomiarowym siatki:
- minimalnego natężenia oświetlenia $E_i^{\min}$,
- minimalnego natężenia awaryjnego $E_i^{\text{aw}}$ w przypadku awarii dowolnej pojedynczej oprawy (odporność $N-1$),
- minimalnego współczynnika oddawania barw $\text{CRI}_i^{\min}$,
- dopuszczalnego pasma temperatury barwowej $[\text{CCT}_i^{\min}, \text{CCT}_i^{\max}]$,
- ograniczeń budżetowych ($B$), limitu liczby opraw ($P_{\max}$) oraz technicznego progu ściemniania ($u_t^{\min}$).

### 1.2. Sformułowanie matematyczne (MINLP)
Niech $P$ oznacza regularną siatkę dopuszczalnych punktów montażowych na wysokości $H$, a $I$ siatkę punktów kontrolnych na płaszczyźnie roboczej $h_r$ ($\Delta H = H - h_r$). Dla każdego punktu $i \in I$ definiuje się sąsiedztwo zasięgu światła $N(i) = \{p \in P : d_{2D}(i, p) \le R\}$. Wkład natężenia $a_{ipt}$ [lx] od oprawy typu $t \in T$ o strumieniu $\Phi_t$ i wykładniku rozsyłu Lamberta $m_t$ wyznaczany jest z uogólnionego prawa Lamberta:

$$a_{ipt} = \begin{cases} MF \cdot \dfrac{I_{0,t} \cdot \cos^{m_t + 1}(\theta_{ip})}{d_{2D}^2(i, p) + \Delta H^2}, & d_{2D}(i, p) \le R \\ 0, & d_{2D}(i, p) > R \end{cases}, \qquad I_{0,t} = \frac{(m_t + 1)\Phi_t}{2\pi}, \quad \cos(\theta_{ip}) = \frac{\Delta H}{\sqrt{d_{2D}^2(i, p) + \Delta H^2}}.$$

**Zmienne decyzyjne:** $x_{pt} \in \{0, 1\}$ (montaż oprawy typu $t$ w punkcie $p$), $u_{pt} \in [0, 1]$ (poziom mocy), $z_{pt} \in \{0, 1\}$ (aktywność oprawy).

**Wielkości fizyczne w punktach $i \in I$** (dla $E_i(X) > 10^{-6}$, w przeciwnym razie $\text{CRI}_i = \text{CCT}_i = 0$):

$$E_i(X) = \sum_{p \in N(i)} \sum_{t \in T} a_{ipt} u_{pt}, \qquad \text{CRI}_i(X) = \frac{\sum_{p \in N(i)} \sum_{t \in T} a_{ipt} u_{pt}\,\text{CRI}_t}{E_i(X)}, \qquad \text{CCT}_i(X) = \frac{\sum_{p \in N(i)} \sum_{t \in T} a_{ipt} u_{pt}\,\text{CCT}_t}{E_i(X)}.$$

**Wielokryterialna funkcja celu:**

$$\min_{X} \; F(X) = \alpha \underbrace{\sum_{p \in P}\sum_{t \in T} c_t x_{pt}}_{C_{\text{inv}}(X)} + \beta \underbrace{\frac{h \cdot c_e}{1000}\sum_{p \in P}\sum_{t \in T} p_t u_{pt}}_{C_{\text{energ}}(X)} + \gamma \underbrace{\sum_{i \in I} w_i \left(E_i(X) - E_i^{\text{ref}}\right)^2}_{C_{\text{nier}}(X)}.$$

**Układ ograniczeń:**
1. $\sum_{t \in T} x_{pt} \le 1 \quad \forall p \in P$ (maksymalnie jedna oprawa w węźle),
2. $u_t^{\min} z_{pt} \le u_{pt} \le z_{pt} \le x_{pt} \quad \forall p \in P, t \in T$ (spójność sterowania i próg ściemniania),
3. $E_i(X) \ge E_i^{\min}, \quad \text{CRI}_i(X) \ge \text{CRI}_i^{\min}, \quad \text{CCT}_i^{\min} \le \text{CCT}_i(X) \le \text{CCT}_i^{\max} \quad \forall i \in I$,
4. $C_{\text{inv}}(X) \le B, \qquad \sum_{p \in P}\sum_{t \in T} x_{pt} \le P_{\max}$,
5. Odporność na awarię pojedynczej oprawy ($N-1$) zapisana w postaci równoważnej:

$$E_i^{\text{worst}}(X) = E_i(X) - \max_{p \in N(i)} \left(a_{ip, t_p} u_p\right) \ge E_i^{\text{aw}} \quad \forall i \in I.$$

**Własność dekompozycji (wykorzystana do weryfikacji dokładnej):** dla ustalonego wektora dyskretnego typów opraw $t$, wszystkie ograniczenia fotometryczne (w tym zlinearyzowane ilorazy $\text{CRI}_i$ i $\text{CCT}_i$ po pomnożeniu przez $E_i(u) > 0$ oraz zbiór $|S|$ nierówności awaryjnych $N-1$) są **liniowe** względem wektora $u$, a funkcja celu $F(u)$ jest **wypukła kwadratowo** (QP). Dla małych instancji ($|P| \le 8$) umożliwia to wyznaczenie dokładnego globalnego optimum MINLP poprzez przegląd dopuszczalnych konfiguracji $t$ połączony z rozwiązaniem wypukłego podproblemu QP (`SLSQP` z analitycznym gradientem).

---

## 2. Algorytm Ewolucyjny (AE)

### 2.1. Reprezentacja chromosomu i funkcja przystosowania
Zamiast rzadkiej macierzy binarnej $x_{pt}$ osobnik kodowany jest bezpośrednio jako para macierzy 2D o wymiarze siatki montażowej `(R_p, C_p)`:
- `t_grid` (`uint8`): typ oprawy $t_p \in \{0, 1, \dots, |T|\}$ ($0$ = brak oprawy),
- `u_grid` (`float32`): poziom sterowania $u_p \in [0, 1]$ z automatyczną projekcją `enforce_consistency()` zapewniającą konstrukcyjne spełnienie ograniczeń (1) i (2).

Dla wariantu z zewnętrzną funkcją kary minimalizowana jest dynamiczna funkcja przystosowania:

$$F_{\text{oceny}}(X, g) = F(X) + s(g)\cdot\left(\lambda_{E,0} K_E + \lambda_{\text{CRI},0} K_{\text{CRI}} + \lambda_{\text{CCT},0} K_{\text{CCT}} + \lambda_{Q,0} K_Q + \lambda_{BP,0} K_{B,P}\right), \quad s(g) = \left(1 + 4\cdot\frac{g}{G_{\max}}\right)^2,$$

gdzie $K_E, K_{\text{CRI}}, K_{\text{CCT}}, K_Q, K_{B,P}$ to znormalizowane kwadratowe miary naruszeń. Ponieważ zmiana $s(g)$ między pokoleniami modyfikuje wartość przystosowania osobników niedopuszczalnych, na początku każdej epoki $g$ wykonywana jest operacja `rescore(g)` zapewniająca spójne porównywanie elity i rodziców.

### 2.2. Schemat (pseudokod) algorytmu

```text
1. Prekomputacja modelu fotometrycznego (rzadkie macierze CSR i CSC współczynników a_ipt).
2. Inicjalizacja populacji P(0) (hybrydowa: udział heurystyczny h_r + losowy 1 - h_r) oraz ewaluacja dla g = 0.
3. Wyznaczenie lidera startowego (initial_best) oraz najlepszego rozwiązania dopuszczalnego (best_feasible).
4. Dla g = 1 .. G_max:
   a) Przeliczenie kar dla bieżącej epoki: rescore(P, g).
   b) Elityzm: skopiowanie n_elites = max(1, floor(e * N)) najlepszych osobników
      (z zachowaniem best_feasible, jeśli został dotychczas znaleziony).
   c) Adaptacja parametrów:
      - liniowe wygaszanie sigma(g) od sigma_init = 0.15 do sigma_min = 0.03,
      - podbicie p_m = min(0.5, 2 * p_m_0) przy stagnacji > 15 epok.
   d) Generowanie potomstwa do rozmiaru N:
      - selekcja dwóch rodziców (turniej / turniej Deba / selekcja rangowa),
      - z prawd. p_c = 0.80 krzyżowanie (przestrzenne 2D + BLX-alpha lub jednorodne),
      - 4-trybowa mutacja domenowa (montaż/demontaż 30%, zmiana typu 20%, Gauss na u_p 35%, migracja 2D 15%),
      - opcjonalna naprawa repair_feasibility() wymuszająca B i P_max.
   e) Ewaluacja potomstwa, aktualizacja statystyk operatorów, liderów i licznika stagnacji.
   f) Opcjonalny restart: przy stagnacji będącej wielokrotnością restart_stagnation podmiana
      dolnej części populacji (50%) na świeżo wygenerowane osobniki.
   g) Rejestracja diagnostyki epoki (fitness min/mean/max, feasible_ratio, różnorodność Hamminga, duplikaty).
   h) Jeśli stagnation >= stagnation_limit -> wcześniejsze zatrzymanie.
5. Zwrócenie best_feasible (jeśli istnieje) lub best_overall wraz z historią, statystykami i profilem czasu.
```

### 2.3. Opracowane warianty i mechanizmy własne
- **Inicjalizacja hybrydowa (`PopulationInitializer`):** łączy losowe rozmieszczenie z heurystyką strefową dobierającą oprawy spełniające lokalne normy $\text{CRI}/\text{CCT}$ w regularnych/naprzemiennych węzłach siatki w granicach budżetu.
- **Trzy metody selekcji:**
  1. `tournament` ($k=3$): turniej minimalizujący dynamiczne $F_{\text{oceny}}(X, g)$,
  2. `deb_tournament` ($k=3$): turniej priorytetu dopuszczalności (reguły Deba) — dowolny osobnik dopuszczalny wygrywa z niedopuszczalnym, dwa dopuszczalne porównywane są po $F(X)$, a dwa niedopuszczalne po sumarycznym naruszeniu ograniczeń $\sum K$,
  3. `rank`: liniowa selekcja rangowa (ciśnienie selekcyjne $s=1{,}7$).
- **Dwa operatory krzyżowania:**
  1. `spatial_2d`: cięcie poziome lub pionowe na macierzy 2D zachowujące spójne podbloki strefowe + uśrednianie mocy BLX-$\alpha$ ($\alpha_{\text{BLX}}=0{,}25$) w pasie brzegowym cięcia,
  2. `uniform`: krzyżowanie jednorodne po komórkach siatki z BLX-$\alpha$ na wspólnych oprawach.
- **Operator naprawy (`repair_feasibility`):** w przypadku przekroczenia $P_{\max}$ lub $B$ iteracyjnie wygasza oprawy w rejonach o największym lokalnym nadmiarze natężenia $(E_i - E_i^{\text{ref}})/E_i^{\text{ref}}$ (z premią za koszt przy przekroczeniu budżetu), korzystając z szybkiego dostępu kolumnowego do rzadkich macierzy CSC.
- **Miernik różnorodności i telemetria:** dokładny średni znormalizowany dystans Hamminga wyznaczany wektorowo w czasie $O(N \cdot |P| \cdot |T|)$ zamiast $O(N^2 \cdot |P|)$, zliczanie unikalnych genotypów/duplikatów, efektywność reprodukcji względem rodziców oraz dokładny profil czasowy wszystkich etapów AE.

### 2.4. Parametry bazowe algorytmu

| Parametr | Symbol | Wartość bazowa | Uwagi |
| :--- | :---: | :---: | :--- |
| Rozmiar populacji | $N$ | $100$ | badany także dla małej instancji ($60$) |
| Maksymalna liczba epok | $G_{\max}$ | $500$ | wcześniejsze zatrzymanie przy stagnacji $\ge 50$ |
| Udział heurystyczny w $P(0)$ | $h_r$ | $0{,}30$ | badane warianty: $0{,}00,\; 0{,}30,\; 0{,}60$ |
| Prawdopodobieństwo krzyżowania | $p_c$ | $0{,}80$ | $\alpha_{\text{BLX}} = 0{,}25$ |
| Bazowe prawd. mutacji | $p_m$ | $1/|P|$ | adaptacyjne podbicie $\times 2$ przy stagnacji $> 15$ |
| Perturbacja Gaussa mocy | $\sigma$ | $0{,}15 \to 0{,}03$ | liniowe wygaszanie w trakcie ewolucji |
| Rozmiar turnieju / elityzm | $k,\; e$ | $3,\; 5\%$ | zachowanie lidera dopuszczalnego |
| Kary bazowe | $\lambda_0$ | $5\cdot 10^6$ | skalibrowane w Eksperymencie 2 (wzrost z $5\cdot 10^4$) |

---

## 3. Aplikacja — stanowisko badawcze

### 3.1. Wymagania uruchomieniowe i architektura
Aplikacja zaimplementowana została w języku **Python 3.12** z wykorzystaniem bibliotek `numpy` (obliczenia wektorowe), `scipy` (macierze rzadkie CSR/CSC oraz solver `SLSQP` dla weryfikacji dokładnej), `matplotlib` (wizualizacje 2D i wykresy zbiorcze) oraz `pytest` / `pytest-cov` (testy automatyczne).

Moduły pakietu `src/lighting_ea/`:
- `schemas.py` — definicje struktur danych (`HallConfig`, `ZoneSpec`, `FixtureCatalog`, `EAParams`, `Chromosome`, `EvalResult`, `ConstraintReport`),
- `photometry.py` — generacja siatek $P, I$, przypisanie stref i prekomputacja macierzy CSR $a_{ipt}$,
- `evaluator.py` — zwektoryzowane wyznaczanie $E_i, E_i^{\text{worst}}, \text{CRI}_i, \text{CCT}_i$, funkcji celu $F(X)$ i kar,
- `operators.py` — inicjalizacja, selekcje (`tournament`, `deb_tournament`, `rank`), krzyżowania (`spatial_2d`, `uniform`), mutacje, naprawa i miary różnorodności,
- `engine.py` — pętla pokoleń, adaptacja, opcjonalny restart, zbieranie `RunHistory`, `OperatorStats` i `TimingBreakdown`,
- `instances.py` — zestaw 6 instancji testowych, 3 scenariusze wag, dokładny solver `solve_small_exact()` oraz serializacja JSON,
- `viz.py` — kompletny zestaw funkcji wykresowych zapisujących ryciny PNG (180 DPI).

### 3.2. Format danych wejściowych / wyjściowych i funkcjonalność CLI
- **Wejście:** pliki konfiguracyjne JSON w katalogu `data/instances/` (sekcje `hall`, `catalog`, `params`) lub predefiniowane generatory parametryczne dostępne przez flagę `--instance`.
- **Wyjście numeryczne:** pliki wynikowe JSON (`results/*.json`) zawierające porównanie rozwiązania startowego i końcowego, macierze `t_grid` i `u_grid`, podsumowanie fotometryczne per strefa, statystyki operatorów, rozkład czasu CPU, pamięć oraz pełną historię pokoleń; dla badań zbiorczych również tabela surowa `results/benchmarks_runs.csv` oraz agregacja `results/benchmarks_summary.json`.
- **Funkcjonalność stanowiska:**
  - `python3 main.py` — szybkie uruchomienie instancji bazowej z raportem tekstowym,
  - `python3 scripts/run_single.py` — konfigurowalne stanowisko pojedynczej symulacji z eksportem JSON i 5 wykresów (zbieżność, dynamika populacji, 4 mapy 2D, porównanie start vs koniec, profil czasowo-operatorowy),
  - `python3 scripts/run_benchmarks.py` — wieloprocesowy generator 7 eksperymentów statystycznych i wszystkich wykresów porównawczych.

---

## 4. Testowanie poprawności implementacji

Zaimplementowano zestaw **18 zautomatyzowanych testów** w katalogu `tests/` uruchamianych poleceniem `python3 -m pytest -v --cov=src/lighting_ea`.

### 4.1. Zakres i poziomy testów
- **Testy modułowe i białoskrzynkowe (`test_encoding.py`, `test_evaluator.py`, `test_operators.py`):**
  - spójność kodowania (`enforce_consistency`), izolacja kopii oraz dwukierunkowa konwersja do macierzy binarnych $(x_{pt}, u_{pt}, z_{pt})$,
  - **weryfikacja odręczna modelu Lamberta:** porównanie $a_{ipt}$ ze wzorem analitycznym dla $d_{2D}=0$, $d_{2D}=4\text{ m} \le R$ oraz odcięcia $d_{2D} > R \Rightarrow a_{ipt} = 0$,
  - **weryfikacja równoważności $E_i^{\text{worst}}$ vs pełna pętla po $Q$:** ręczne wyłączanie kolejno każdej aktywnej oprawy i sprawdzenie zgodności z szybkim wyznaczaniem `reduceat` z dokładnością `atol=1e-5`,
  - **analiza wartości brzegowych:** pusty chromosom (brak `NaN`/`Inf`, poprawne zliczanie nieoświetlonych punktów), skrajnie przeładowany chromosom ($60\times\text{Typ 4}$, $84\,000$ PLN) naprawiany zawsze poniżej $B$ i $P_{\max}$, zdegenerowane siatki $1\times 1$, mutacja z $p_m = 0$,
  - weryfikacja ręcznych wzorów na $C_{\text{inv}}, C_{\text{energ}}, C_{\text{nier}}$ oraz zgodności `rescore(g)` z pełną ewaluacją.
- **Testy integracyjne, systemowe i „złośliwe” (`test_engine_and_instances.py`):**
  - powtarzalność bitowa wyników dla ustalonego `seed`,
  - weryfikacja AE względem dokładnego optimum globalnego na małej instancji `small_exact`,
  - obsługa przypadku złośliwego (`infeasible`: niemożliwe $\text{CRI}_{\min}=98 > 95$ i budżet $10\,000$ PLN) — bez wyjątków i wartości `NaN`, z precyzyjnym raportem naruszeń,
  - testy dymne wszystkich wariantów selekcji, krzyżowania, restartu, serializacji JSON oraz generacji wykresów PNG.

### 4.2. Wyniki testów i pokrycie kodu (białoskrzynkowe)
Wszystkie **18/18 testów zakończyło się sukcesem**. Pokrycie instrukcji kodu (statement coverage) w rdzeniu matematyczno-ewolucyjnym wyniosło **96–100%**:

| Moduł | Instrukcje | Niepokryte | Pokrycie |
| :--- | :---: | :---: | :---: |
| `schemas.py` | 181 | 0 | **100%** |
| `photometry.py` | 55 | 0 | **100%** |
| `evaluator.py` | 106 | 0 | **100%** |
| `instances.py` | 173 | 4 | **98%** |
| `operators.py` | 349 | 11 | **97%** |
| `engine.py` | 313 | 11 | **96%** |
| `viz.py` | 395 | 141 | **64%** *(pozostałe funkcje użyte w `run_benchmarks.py`)* |
| **Razem (cały pakiet)** | **1579** | **167** | **89%** *(98,1% bez `viz.py`)* |

---

## 5. Eksperymenty obliczeniowe

### 5.1. Metodyka badań i środowisko testowe
- **Środowisko:** Linux x86_64, procesor AMD Ryzen AI 9 365 (20 wątków logicznych), Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4, Matplotlib 3.6.3.
- **Statystyka (metody ulosowione):** z uwagi na stochastyczny charakter AE każdy scenariusz uruchamiano wielokrotnie dla niezależnych ziaren losowych ($n = 15$ w badaniach głównych, $n = 10$ w kalibracji i analizie wag, $n = 5$ w testach skalowalności — łącznie **275 uruchomień** w ramach pakietu zbiorczego + symulacje referencyjne). Wyznaczano odsetek rozwiązań dopuszczalnych, średnią, medianę, odchylenie standardowe, minimum, maksimum, średnią liczbę epok, czas wykonania, zużycie pamięci oraz wskaźniki różnorodności i efektywności operatorów.

### 5.2. Zdefiniowane zadania testowe (pliki w `data/instances/`)

| Instancja | Plik JSON | Wymiary hali | $|P|$ | $|I|$ | $|T|$ | Strefy | $B$ [PLN] | $P_{\max}$ | Charakterystyka |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `small_exact` | `small_exact.json` | $12 \times 8\text{ m}$ | 6 | 24 | 2 | 2 | 5 000 | 5 | Mała — znane dokładne optimum MINLP/QP |
| `medium` | `medium.json` | $32 \times 20\text{ m}$ | 40 | 160 | 4 | 3 | 28 000 | 28 | Średnia hala 3-strefowa |
| `default` | `default.json` | $40 \times 24\text{ m}$ | 60 | 240 | 4 | 3 | 36 000 | 38 | Skalibrowana instancja bazowa |
| `large` | `large.json` | $60 \times 32\text{ m}$ | 120 | 480 | 4 | 4 | 80 000 | 78 | Duża hala 4-strefowa (skalowalność) |
| `tight` | `tight.json` | $40 \times 24\text{ m}$ | 60 | 240 | 4 | 3 | 31 500 | 34 | Przypadek brzegowy / ciasny budżet |
| `infeasible` | `infeasible.json` | $40 \times 24\text{ m}$ | 60 | 240 | 4 | 3 | 10 000 | 10 | Przypadek złośliwy ($\text{CRI}_{\min}=98 > 95$) |

---

### 5.3. Symulacja referencyjna instancji bazowej — przebieg, rozwiązanie i profil czasowy

Dla instancji bazowej `default` ($40\times 24\text{ m}$, `deb_tournament`, `seed=42`) algorytm znalazł w pełni dopuszczalne rozwiązanie w 352 epokach (wczesne zatrzymanie po 50 epokach bez poprawy) w czasie **8,68 s** przy szacowanym zapotrzebowaniu na pamięć **1 082,4 KB** ($\approx 1{,}06\text{ MB}$). Funkcja celu zmalała z $564\,184{,}7$ (rozwiązanie startowe niedopuszczalne, 22 naruszenia norm) do **$171\,639{,}4$** (redukcja o **69,6%**, **0 naruszeń**).

| Strefa funkcjonalna | $E_{\min}$ / norma [lx] | $E_{\text{sr}}$ [lx] | $U_0 = E_{\min}/E_{\text{sr}}$ | $E_{\text{aw,min}}$ / norma [lx] | $\text{CRI}_{\min}$ / norma | Zakres $\text{CCT}$ [K] | Naruszenia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0: Montaż precyzyjny | **500,1** / 500 | 610,4 | 0,82 | **200,2** / 200 | **90,3** / 90 | [4496, 4786] | 0 |
| 1: Ciągi produkcyjne | **300,0** / 300 | 407,8 | 0,74 | **151,7** / 120 | **80,4** / 80 | [4283, 4500] | 0 |
| 2: Magazyn | **151,2** / 150 | 242,2 | 0,62 | **60,1** / 60 | **76,0** / 70 | [4058, 4404] | 0 |

Zainstalowano **36 z 38** dopuszczalnych opraw za łączną kwotę **CAPEX = 32 150 PLN** (oszczędność 3 850 PLN względem budżetu), przy rocznym koszcie energii **OPEX = 14 637,7 PLN/rok**: 18 szt. `LED Precision 180W` (strefa montażu), 11 szt. `LED High-Bay 150W` (ciągi produkcyjne), 6 szt. `LED Magazyn 100W` (magazyn) oraz 1 szt. `LED High-Power 240W` (narożnik o najwyższym zapotrzebowaniu strumienia).

![Przebieg zbieżności AE](figures/fig01_convergence.png)

![Dynamika populacji i adaptacja parametrów AE](figures/fig02_population_diagnostics.png)

![Mapy fotometryczne 2D instancji bazowej](figures/fig03_hall_heatmaps.png)

![Porównanie rozwiązania startowego i końcowego](figures/fig04_initial_vs_final.png)

![Profil czasowy i efektywność reprodukcji](figures/fig05_operator_timing.png)

**Interpretacja przebiegu:**
- Pierwsze dopuszczalne rozwiązanie pojawia się ok. epoki 12, a odsetek osobników dopuszczalnych stabilizuje się w przedziale 15–40%. Gwałtowna redukcja $F(X)$ w pierwszych 100 epokach wynika głównie ze spadku składowej nierównomierności $\gamma C_{\text{nier}}$ (z 475 tys. do 95,6 tys.).
- Różnorodność Hamminga spada z $0{,}64$ w $P(0)$ do ok. $0{,}10\text{–}0{,}16$ bez przedwczesnego załamania do zera; adaptacyjne podbicie $p_m$ w okolicach epok 170, 235, 290 i 320 lokalnie odświeża populację.
- Dominującym kosztem obliczeniowym jest **ewaluacja (60,7% czasu CPU)**, następnie mutacja (15,6%), naprawa (9,3%) i krzyżowanie (8,5%). Spośród 33 440 ocenionych potomków 18,6% było w pełni dopuszczalnych, 21,8% poprawiło średnią wartość przystosowania rodziców, a 7,3% pobiło lepszego rodzica.

---

### 5.4. Eksperyment 1: Weryfikacja dokładności AE względem optimum globalnego (`small_exact`, $n=15$)

**Cel:** Sprawdzenie, jak blisko dokładnego optimum globalnego pracuje AE na małym zadaniu weryfikowalnym analitycznie.

Solver dokładny (`solve_small_exact`) sprawdził wszystkie **658** dopuszczalnych budżetowo konfiguracji dyskretnych w **0,08 s**, wyznaczając globalne optimum **$F^* = 60\,653{,}7$** (CAPEX $= 4\,850$ PLN, OPEX $= 2\,128{,}3$ PLN/rok, 5 opraw).

| Metoda | Dopuszczalność | Średnia $F(X)$ | Mediana $F(X)$ | Odch. std. | Min $F(X)$ | Max $F(X)$ | Śr. luka [%] | Śr. epoki |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Optimum dokładne (MINLP/QP)** | **100%** | **60 653,7** | — | — | **60 653,7** | — | **0,00%** | — |
| AE — turniej z karą | 100% (15/15) | 63 269,8 | 63 335,6 | 1 487,1 | 60 584,8* | 65 622,7 | +4,31% | 118,4 |
| AE — turniej Deba | 100% (15/15) | 64 705,8 | 65 127,8 | 1 349,1 | 62 646,0 | 67 300,6 | +6,68% | 94,7 |

*\*Różnica $-0{,}11\%$ w najlepszym przebiegu AE względem `SLSQP` wynika z zachowawczego marginesu numerycznego $10^{-5}$ zastosowanego w ograniczeniach podproblemu QP dla zabezpieczenia przed błędem zaokrągleń `float32`.*

![Eksperyment 1 — weryfikacja względem optimum dokładnego](figures/fig06_exp1_small_exact.png)

**Wnioski:** Oba warianty AE osiągnęły 100% dopuszczalności i średnią lukę optymalności rzędu 4,3–6,7%. Na małej instancji wariant karowy osiąga lepszą średnią od turnieju Deba, ponieważ łagodniejsza kara na początku ewolucji pozwala na przekraczanie barier niedopuszczalności między izolowanymi lokalnymi optimami.

---

### 5.5. Eksperyment 2: Kalibracja współczynnika kary zewnętrznej $\lambda_0$ ($n=10$)

**Cel:** Zbadanie wpływu bazowej wagi kary $\lambda_0$ na osiągalność rozwiązań dopuszczalnych i jakość $F(X)$ dla standardowego turnieju z dynamicznym wzrostem kar $s(g)$.

| $\lambda_0$ | Dopuszczalność | Śr. naruszeń (pkt) | Śr. $F_{\text{oceny}}$ | Śr. dop. $F(X)$ | Mediana dop. $F(X)$ | Min dop. $F(X)$ | Śr. epoki |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $5 \cdot 10^4$ *(prototyp)* | **0%** (0/10) | 30,0 | 131 663 | — | — | — | 500,0 |
| $5 \cdot 10^5$ | **30%** (3/10) | 11,6 | 162 848 | 194 242 | 164 790 | 162 734 | 478,4 |
| $2 \cdot 10^6$ | **90%** (9/10) | 1,3 | 218 053 | 225 433 | 201 439 | 189 265 | 363,3 |
| **$5 \cdot 10^6$ *(kalibracja)*** | **100%** (10/10) | **0,0** | **182 921** | **182 921** | **181 664** | **136 842** | **310,8** |
| $1 \cdot 10^7$ | **100%** (10/10) | 0,0 | 199 311 | 199 311 | 199 422 | 170 896 | 282,1 |

![Eksperyment 2 — kalibracja kary bazowej](figures/fig07_exp2_penalty_calibration.png)

**Interpretacja:** Wykryto istotny problem pierwotnych parametrów prototypu: przy $\lambda_0 = 5\cdot 10^4$ algorytm w 0/10 uruchomień uzyskał rozwiązanie dopuszczalne. Wynika to z natury kwadratowej kary zewnętrznej — dla 1–2% niedoboru natężenia w narożniku hali kwadrat błędu $(0{,}02)^2 = 4\cdot 10^{-4}$ daje karę rzędu zaledwie kilkuset jednostek, podczas gdy usunięcie naruszenia podnosi składnik $\gamma C_{\text{nier}}$ o kilkadziesiąt tysięcy. Zwiększenie $\lambda_0$ do **$5\cdot 10^6$** przywraca 100% skuteczności i daje najlepszą średnią $F(X) = 182\,921$, natomiast zbyt duża kara ($10^7$) usztywnia populację i pogarsza średni wynik do $199\,311$.

---

### 5.6. Eksperyment 4: Wpływ inicjalizacji populacji początkowej $P(0)$ ($n=15$)

**Cel:** Ocena wpływu udziału osobników generowanych heurystyką domenową (`heuristic_ratio` $\in \{0\%, 30\%, 60\%\}$) na skuteczność i jakość wyników (instancja bazowa, selekcja Deba).

| Inicjalizacja $P(0)$ | Dopuszczalność | Śr. $F(X)$ | Mediana $F(X)$ | Odch. std. | Min $F(X)$ | Śr. CAPEX [PLN] | Śr. oprawy | Dop. potomstwo [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Losowa (0%) | 80% (12/15) | 269 415 | 257 385 | 49 230 | 198 977 | 34 479 | 37,1 | 5,9% |
| Hybrydowa (30%) | **100%** (15/15) | 217 868 | 213 845 | 26 540 | **165 291** | 31 870 | 36,6 | 18,1% |
| **Heurystyczna (60%)** | **100%** (15/15) | **206 665** | **198 092** | **24 095** | 176 286 | **31 313** | **36,3** | **18,3%** |

![Eksperyment 4 — wpływ inicjalizacji](figures/fig08_exp4_initialization.png)

**Wnioski:** Inicjalizacja czysto losowa zawodzi w 20% uruchomień i generuje wyniki średnio o **23–30% gorsze** (przy niemal dwukrotnie większym rozrzucie). Wprowadzenie heurystyki strefowej w $P(0)$ zwiększa odsetek dopuszczalnego potomstwa ponad trzykrotnie (z 5,9% do 18,3%) i gwarantuje 100% skuteczności. Wariant 30% osiągnął najniższe pojedyncze minimum ($165\,291$), natomiast wariant 60% wykazał najlepszą średnią i powtarzalność.

---

### 5.7. Eksperyment 3 i 5: Benchmark statystyczny i porównanie mechanizmów AE ($n=15$)

**Cel:** Statystyczna ocena powtarzalności instancji bazowej oraz porównanie wpływu metod selekcji, operatora krzyżowania, naprawy i restartu populacji.

| Wariant AE | Dopuszczalność | Śr. $F(X)$ | Mediana $F(X)$ | Odch. std. | Min $F(X)$ | Śr. epoki | Różnor. końc. | Dop. potom. [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turniej (kara, $\lambda_0=5\cdot 10^6$)** | **100%** (15/15) | **205 049** | **198 350** | 27 934 | 179 020 | **272,3** | 0,144 | 0,6% |
| Turniej Deba | **100%** (15/15) | 217 868 | 213 845 | 26 540 | **165 291** | 422,6 | 0,113 | **18,1%** |
| Selekcja rangowa | 87% (13/15) | 256 224 | 245 470 | 50 851 | 196 686 | 312,3 | 0,246 | 0,2% |
| Krzyżowanie jednorodne (Deb) | **100%** (15/15) | 209 102 | 206 206 | 24 658 | 180 134 | 430,5 | 0,110 | 15,3% |
| Bez naprawy (Deb) | **100%** (15/15) | 216 733 | 214 313 | **18 717** | 187 547 | 429,5 | 0,123 | 17,7% |
| Deb + restart (co 25 epok) | **100%** (15/15) | 216 272 | 212 828 | 25 888 | 172 082 | 447,2 | 0,111 | 17,8% |

![Eksperyment 5 — porównanie wariantów mechanizmów AE](figures/fig09_exp5_mechanisms.png)

**Interpretacja porównawcza:**
- **Selekcja:** Selekcja rangowa cechuje się zbyt słabą presją selekcyjną (wysoka końcowa różnorodność $0{,}246$, spadek dopuszczalności do 87%, $\bar{F} = 256\,224$). Po właściwej kalibracji $\lambda_0 = 5\cdot 10^6$ klasyczny turniej z karą osiąga najniższą średnią ($205\,049$) i szybszą zbieżność ($272$ epoki), ponieważ utrzymuje w populacji rozwiązania „przygraniczne” ułatwiające przechodzenie między lokalnymi minimami. Z kolei **turniej Deba** jest całkowicie odporny na kalibrację $\lambda_0$, generuje ponad 30-krotnie więcej dopuszczalnego potomstwa (18,1% vs 0,6%) i znalazł absolutnie najlepsze pojedyncze rozwiązanie ($165\,291$).
- **Krzyżowanie:** Krzyżowanie jednorodne (w parze z selekcją Deba) obniżyło średnią funkcję celu o 4,0% względem pojedynczego cięcia 2D ($209\,102$ vs $217\,868$), gdyż efektywniej wymienia niezależne lokalne poprawki w odległych strefach hali.
- **Naprawa i restart:** W wariancie Deba wyłączenie naprawy nie obniżyło skuteczności (selekcja sama odrzuca przekroczenia budżetu), skracając czas epoki o ~9%. Restart populacji przyniósł niewielką poprawę średniej ($216\,272$) kosztem ok. 25 dodatkowych epok.

---

### 5.8. Eksperyment 6: Analiza wrażliwości wag funkcji celu ($n=10$)

**Cel:** Zbadanie kompromisu między kosztem finansowym (CAPEX + 3×OPEX) a jakością równomierności oświetlenia ($C_{\text{nier}}$).

| Scenariusz wag $(\alpha, \beta, \gamma)$ | Dopuszczalność | Śr. CAPEX [PLN] | Śr. OPEX/rok [PLN] | Koszt 3-letni [PLN] | Śr. $C_{\text{nier}}$ [mln $\text{lx}^2$] | Śr. oprawy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ekonomiczny $(1;\; 3;\; 0{,}01)$ | 100% | **31 245** | 15 079 | **76 482** | 6,38 | **36,3** |
| Zrównoważony $(1;\; 3;\; 0{,}02)$ | 100% | 32 345 | 15 101 | 77 649 | 6,17 | 37,6 |
| Jakościowy $(1;\; 1;\; 0{,}10)$ | 100% | 31 815 | **15 030** | 76 905 | **5,66** | 36,9 |

![Eksperyment 6 — analiza wrażliwości wag (kompromis Pareto)](figures/fig10_exp6_weights_pareto.png)

![Eksperyment 6 — mapy 2D scenariusza jakościowego](figures/fig11_exp6_quality_heatmaps.png)

**Wnioski:** Zwiększenie wagi $\gamma$ z $0{,}01$ do $0{,}10$ powoduje redukcję miary nierównomierności $C_{\text{nier}}$ o **11,2%** (z $6{,}38$ do $5{,}66\text{ mln lx}^2$) przy niemal niezmienionym 3-letnim koszcie eksploatacji ($+0{,}55\%$). Dzieje się tak, ponieważ algorytm silniej stroi poziomy ściemniania $u_p$ oraz przesuwa oprawy, ograniczając prześwietlenia w centrum stref przy zachowaniu norm brzegowych.

---

### 5.9. Eksperyment 7: Skalowalność czasowo-pamięciowa oraz przypadki brzegowe i „złośliwe” ($n=5, N=100$)

**Cel:** Oszacowanie złożoności empirycznej dla rosnącego rozmiaru hali oraz test odporności na ciasne ograniczenia i dane sprzeczne.

| Instancja | $|P|\times |I|$ | Dopuszczalność | Śr. dop. $F(X)$ | Śr. naruszenia | Czas epoki [ms] | Łączny czas [s]* | Pamięć [KB] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `small_exact` | $6 \times 24 = 144$ | **100%** (5/5) | 63 767 | 0,0 | 43,7 | 5,6 | 83,4 |
| `medium` | $40 \times 160 = 6\,400$ | **100%** (5/5) | 136 680 | 0,0 | 55,8 | 19,1 | 704,4 |
| `default` | $60 \times 240 = 14\,400$ | **100%** (5/5) | 203 466 | 0,0 | 60,7 | 25,4 | 1 082,4 |
| `large` | $120 \times 480 = 57\,600$ | **100%** (5/5) | 361 494 | 0,0 | 68,9 | 33,0 | 2 234,1 |
| `tight` *(brzegowy)* | $60 \times 240 = 14\,400$ | **80%** (4/5) | 184 167 | 3,0 | 62,6 | 22,8 | 1 082,4 |
| `infeasible` *(złośliwy)* | $60 \times 240 = 14\,400$ | **0%** (0/5) | — | 513,4 | 71,8 | 15,7 | 1 082,4 |

*\*Czasy zmierzone przy równoczesnym obciążeniu wieloprocesowym 18 wątków (w uruchomieniu izolowanym dla `default` czas epoki wynosi ~24 ms, czyli ~8,7 s za 352 epoki).*

![Eksperyment 7 — skalowalność czasowa i pamięciowa](figures/fig12_exp7_scalability.png)

![Eksperyment 7 — mapa naruszeń dla przypadku złośliwego](figures/fig13_exp7_infeasible_heatmaps.png)

**Analiza złożoności (teoria vs pomiar):**
- Teoretyczna złożoność jednej epoki z gęstą macierzą fotometryczną wynosiłaby $O(N \cdot |T| \cdot |P| \cdot |I|)$. Dzięki zastosowaniu stałego promienia zasięgu $R=12\text{ m}$ oraz rzadkich macierzy CSR liczba niezerowych elementów rośnie jedynie liniowo z $|I|$ (niezależnie od $|P|$ dla dużych hal), redukując koszt ewaluacji do $O(N \cdot |T| \cdot \text{nnz}) = O(N \cdot |I|)$.
- Empirycznie: **4-krotny wzrost rozmiaru macierzy $|P|\times|I|$** (z `default`: $14\,400$ do `large`: $57\,600$) spowodował wzrost czasu jednej epoki o zaledwie **13,4%** (z $60{,}7$ do $68{,}9\text{ ms}$) i liniowy wzrost pamięci (z $1{,}08$ do $2{,}23\text{ MB}$), przy utrzymaniu **100% dopuszczalności** również dla dużej hali 4-strefowej!
- Dla przypadku ciasnego `tight` ($B=31\,500$ PLN, $P_{\max}=34$) algorytm uzyskał 80% skuteczności, znajdując rozwiązania poniżej $30\,000$ PLN. Dla przypadku złośliwego `infeasible` zachował pełną stabilność numeryczną, utrzymał limity budżetu ($9\,860 \le 10\,000$ PLN) i jednoznacznie zwizualizował 96 punktów naruszenia niemożliwej normy $\text{CRI}_{\min}=98$ w strefie montażu (`fig13`).

---

## 6. Podsumowanie

### 6.1. Najważniejsze wnioski
1. **Poprawność i wiarygodność modelu:** Implementacja przeszła 18/18 testów jednostkowych i integracyjnych (pokrycie rdzenia 96–100%), w tym weryfikację odręczną prawa Lamberta, równoważności $E_i^{\text{worst}}$ względem wszystkich scenariuszy awarii $N-1$ oraz walidację względem globalnego optimum MINLP/QP na instancji `small_exact` (średnia luka 4,3%).
2. **Kluczowe znaczenie kalibracji kar i inicjalizacji:** Pierwotne parametry kary z prototypu ($\lambda_0 = 5\cdot 10^4$) były o dwa rzędy wielkości zbyt niskie względem skali składnika $\gamma C_{\text{nier}}$, co uniemożliwiało osiągnięcie dopuszczalności. Podniesienie $\lambda_0$ do $5\cdot 10^6$ (lub zastosowanie bezparametrowej selekcji Deba) oraz włączenie 30–60% osobników heurystycznych w $P(0)$ podniosło skuteczność z 0% / 80% do **100%**.
3. **Wydajność i skalowalność:** Zwektoryzowana ewaluacja z rzadkimi macierzami CSR/CSC i równoważnością $E_i^{\text{worst}}$ pozwala optymalizować nawet duże hale ($60\times 32\text{ m}$, 480 punktów kontrolnych, 4 strefy) w czasie ok. 15–33 s przy zapotrzebowaniu pamięci poniżej 2,5 MB.

### 6.2. Stwierdzone problemy
- Przy skrajnie ciasnych ograniczeniach (`tight`) pojedyncze uruchomienia mogą utknąć w nieoptymalnym układzie typów opraw, gdzie lokalne mutacje nie pozwalają na osiągnięcie dopuszczalności (80% skuteczności).
- W wariancie z karą zewnętrzną jakość rozwiązań jest wrażliwa na rząd wielkości $\lambda_0$, podczas gdy selekcja Deba cechuje się nieco większym średnim kosztem przy większej stabilności osiągania dopuszczalności.
- Składnik kwadratowy $C_{\text{nier}}$ dominuje skalę funkcji celu, gdyż na obrzeżach i w narożnikach hali (brak modelu odbić od ścian) spełnienie $E_i^{\min}=500\text{ lx}$ wymusza wyższe natężenie w centrum strefy.

### 6.3. Kierunki dalszego rozwoju
1. **Algorytm memetyczny (AE + lokalny QP):** ponieważ przy ustalonym układzie typów $t_p$ optymalizacja wektora ściemniania $u_p$ jest wypukłym zadaniem kwadratowym (QP), okresowe dostrajanie najlepszych osobników solverem QP znacząco obniżyłoby $C_{\text{nier}}$ i OPEX.
2. **Prawdziwa optymalizacja wielokryterialna (NSGA-II):** wyznaczenie pełnego frontu Pareto $(\text{CAPEX}+\text{OPEX},\; C_{\text{nier}})$ bez konieczności ręcznego doboru wag $\alpha, \beta, \gamma$.
3. **Rozszerzenie modelu fizycznego:** uwzględnienie współczynników odbicia ścian i sufitu (metoda strumienia pośredniego / radiosity) oraz rzeczywistych brył fotometrycznych opraw w formacie IES/LDT.

# BO2-EA-project — Optymalizacja rozmieszczenia opraw oświetleniowych (AE)

Projekt z przedmiotu **Badania Operacyjne II** (Automatyka i Robotyka, AGH w Krakowie).
Implementacja Algorytmu Ewolucyjnego (AE) do dyskretno-ciągłej, wielokryterialnej optymalizacji (MINLP) rozmieszczenia, doboru typu oraz poziomu ściemniania opraw oświetleniowych na hali produkcyjnej z uwzględnieniem norm natężenia oświetlenia ($E_i$), odporności na awarię pojedynczej oprawy ($N-1$), współczynnika oddawania barw ($\text{CRI}_i$) oraz temperatury barwowej ($\text{CCT}_i$).

## Struktura projektu

```text
BO2-EA-project/
├── main.py                         # Szybkie uruchomienie instancji bazowej
├── requirements.txt                # Zależności (numpy, scipy, matplotlib, pytest)
├── src/lighting_ea/
│   ├── schemas.py                  # Struktury danych (HallConfig, FixtureCatalog, EAParams, Chromosome)
│   ├── photometry.py               # Budowa siatek P/I, stref i rzadkich macierzy CSR a_ipt (prawo Lamberta)
│   ├── evaluator.py                # Zwektoryzowana ocena pól optycznych, F(X), kar i awarii N-1
│   ├── operators.py                # Inicjalizacja, selekcja (turniej, Deb, rangowa), krzyżowanie 2D/jednorodne, mutacja, naprawa
│   ├── engine.py                   # Silnik AE, historia pokoleń, różnorodność populacji, statystyki operatorów i profil czasu
│   ├── instances.py                # Zestaw instancji testowych, solver dokładny MINLP/QP dla małej hali, I/O JSON
│   └── viz.py                      # Wykresy zbieżności, diagnostyki populacji, mapy cieplne 2D i wykresy zbiorcze
├── scripts/
│   ├── run_single.py               # Stanowisko badawcze (CLI): pojedyncza symulacja, eksport JSON i 5 wykresów
│   └── run_benchmarks.py           # Kompletny pakiet 7 eksperymentów statystycznych (równoległy)
├── data/instances/                 # Wyeksportowane definicje zadań testowych w formacie JSON
├── tests/                          # Testy jednostkowe i integracyjne (pytest)
├── results/                        # Wyniki uruchomień (JSON, CSV)
└── report/
    ├── sprawozdanie.md             # Sprawozdanie z badań (Markdown z osadzonymi wykresami)
    ├── sprawozdanie.tex            # Źródło LaTeX gotowe do kompilacji (Overleaf / TeX Live)
    └── figures/                    # Wygenerowane wykresy PNG
```

## Wymagania i instalacja

Wymagany Python `>= 3.10` oraz pakiety z `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Uruchamianie

### 1. Szybka symulacja bazowa
```bash
python3 main.py
```

### 2. Stanowisko badawcze — pojedyncza symulacja z wizualizacją
```bash
python3 scripts/run_single.py \
  --instance default \
  --selection deb_tournament \
  --seed 42 \
  --output-dir results/single_default
```
Dostępne instancje: `default`, `small_exact`, `medium`, `large`, `tight`, `infeasible` (lub własny plik `--config data/instances/default.json`).
Pełna lista opcji: `python3 scripts/run_single.py --help`.

### 3. Kompletne badania statystyczne (7 eksperymentów + wykresy)
```bash
python3 scripts/run_benchmarks.py --seeds 15
```

### 4. Testy automatyczne (`pytest`)
```bash
python3 -m pytest -v
```

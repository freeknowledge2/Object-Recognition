# MODEL AUDIT REPORT — Object-Recognition (klasyfikator STL-10)

**Repozytorium:** https://github.com/freeknowledge2/Object-Recognition (commit `3a1b38d`, jedyny commit)
**Audytowany artefakt:** `best_model_STL10.pt` (Git LFS, SHA-256 `f49f4304…db21`, 296 798 132 B; hash zgodny ze wskaźnikiem LFS)
**Data audytu:** 2026-12-14
**Środowisko pomiarowe:** chmurowy kontener Linux, Intel Xeon @ 2.10 GHz, 4 vCPU, 15 GB RAM, **brak GPU**; Python 3.13, osobny venv: torch 2.15.0, torchvision 0.29.2, numpy 2.5.5, Pillow 13.0.0, scikit-learn 1.10.0.
**Integralność:** kod i wagi w repozytorium nie zostały zmienione (`git status` czysty, hash wag niezmieniony po testach). Nie prowadzono żadnego treningu. Wszystkie skrypty i surowe wyniki są w katalogu `scripts/` i `results/` obok tego raportu.

Oznaczenia w raporcie:
- **[ZMIERZONE]** — wynik rzeczywistego uruchomienia z podaną komendą,
- **[Z REPO]** — fakt odczytany z kodu, dokumentacji albo z zawartości checkpointu,
- **[OCENA]** — wniosek lub hipoteza audytora, niezweryfikowana eksperymentem.

---

## 1. Executive Summary

Projekt to **klasyfikator obrazów** (jedna etykieta na obraz, 10 klas STL-10). Nie jest to detektor obiektów: nie zwraca ramek ani lokalizacji, więc metryki detekcji (mAP, IoU, ramki) nie mają tu zastosowania. Model to ResNet-50 (transfer learning z ImageNet) z własną głowicą MLP, trenowany i używany na obrazach 96×96 px.

Najważniejsze wnioski:

1. **Deklarowana dokładność 91,96% na STL-10 jest prawdziwa.** [ZMIERZONE] Na pełnym oficjalnym zbiorze testowym STL-10 (8000 obrazów) z dokładnie tym preprocessingiem, którego używa repo, uzyskałem **91,96%** (95% CI bootstrap: 91,37–92,56%), czyli dokładnie tyle, ile zapisano w checkpoincie. Macro-F1 = 0,920.
2. **Wynik ma jednak skazę metodologiczną.** [Z REPO] Checkpoint wybierano po najlepszym *test accuracy* (nie ma osobnego zbioru walidacyjnego). W tym przypadku najlepsza epoka to akurat ostatnia (100), a wahania w ostatnich 20 epokach mają odchylenie standardowe 0,17 pp, więc zawyżenie jest niewielkie (szacuję ≤0,3 pp) [OCENA]. Duplikaty train/test w STL-10 istnieją (~19 niemal identycznych par, łącznie do ~60 podobnych), ale ich wpływ jest pomijalny: 91,94% po ich usunięciu [ZMIERZONE].
3. **Generalizacja poza dystrybucję STL-10 jest słaba, a część deklaracji z dokumentacji jest sprzeczna z pomiarami.** [ZMIERZONE]
   - CIFAR-10 (9 wspólnych klas): **33,2%**, a `docs/BENCHMARKS.md` deklaruje 87,3%.
   - Rozmycie Gaussa (r=2): **24,5%** (spadek o 67 pp), a dokumentacja deklaruje spadek o 5,1%.
   - Zasłonięcie 25% obrazu: **67,5%** (spadek o 24 pp), a dokumentacja deklaruje spadek o 8,4%.
   - Obraz o niskiej rozdzielczości (32 px przeskalowane do 96): 51%; 24 px: 23%.
   - Rotacja 90°/180° i odbicie pionowe: około 48–52%.
4. **Model nie potrafi powiedzieć „nie wiem”.** [ZMIERZONE] Czysty szum losowy jest w 100% klasyfikowany jako „cat” z pewnością ~90%. 85,5% zdjęć przedmiotów spoza 10 klas (Caltech-101: krzesła, laptopy, zegarki itd.) dostaje pewność powyżej 50%, a 38% powyżej 90%. AUROC wykrywania obrazów spoza klas na podstawie pewności softmax wynosi tylko 0,67.
5. **Kod inferencji działa, ale projekt jest niekompletny i nieodtwarzalny.** [Z REPO] W repozytorium brakuje skryptu treningowego (`colab_training.py`) oraz narzędzi `quick_predict.py` i `use_model.py`, choć README i dokumentacja je opisują. Nie ma testów. `requirements.txt` zawiera pakiet `tk`, który z PyPI instaluje niezwiązaną bibliotekę („TensorKit”), a nie tkinter.
6. **Wydajność na CPU jest dobra.** [ZMIERZONE] 21 ms na obraz przy batchu 1 (47 obr./s) i ok. 118 obr./s przy batchu 32 na 4 vCPU. Plik wag ma jednak 283 MiB, z czego 188 MiB to stan optymalizatora, który jest zbędny do inferencji.

**Odpowiedź w jednym zdaniu:** to poprawnie wytrenowany, typowy model bazowy dla benchmarku STL-10 (rzetelne ~92% w warunkach benchmarku), ale bez odporności na zmianę warunków, bez mechanizmu odrzucania i z dokumentacją, która w kilku miejscach podaje liczby niezgodne z rzeczywistością. Nadaje się do nauki i eksperymentów, a nie do zastosowań praktycznych.

---

## 2. Repository Analysis

### 2.1 Struktura [Z REPO]

```
Object-Recognition/
├── best_model_STL10.pt   # 297 MB (Git LFS) – checkpoint: model + optimizer + historia
├── gui_classifier.py     # 351 linii – GUI tkinter (definicja modelu + inferencja)
├── predict_simple.py     # 59 linii – CLI top-3 (definicja modelu + inferencja)
├── test_gui.py           # 45 linii – sprawdza importy i uruchamia GUI (nie jest testem)
├── requirements.txt      # 11 pakietów bez przypiętych wersji
├── README.md, PROJECT_STATUS.md, PROJECT_STRUCTURE.md, GIT_SETUP.md, CONTRIBUTING.md, LICENSE (MIT)
└── docs/ API.md, BENCHMARKS.md, TRAINING.md
```

Kod Pythona: 455 linii, z czego model i inferencja to ok. 60 linii, a reszta to GUI. Dokumentacja: ok. 1900 linii.

**Pliki opisane w README i docs, których nie ma w repozytorium:** `colab_training.py` (cały pipeline treningowy), `quick_predict.py`, `use_model.py`, `training_results.png`. W efekcie **nie da się odtworzyć ani zweryfikować treningu na podstawie kodu**. Konfigurację treningu znamy wyłącznie z dokumentacji i z zawartości checkpointu.

### 2.2 Pipeline: od obrazu do predykcji [Z REPO, zweryfikowane uruchomieniem]

1. `Image.open(path).convert('RGB')`
2. `transforms.Resize((96, 96))`: **zniekształcające** skalowanie do kwadratu 96×96, bez zachowania proporcji i bez przycinania.
3. `ToTensor()` i `Normalize(mean=(0.4467, 0.4398, 0.4066), std=(0.2603, 0.2566, 0.2713))`, czyli statystyki STL-10, a nie ImageNet.
4. `SmartModel`: ResNet-50 (feature map na wyjściu 3×3×2048 dla wejścia 96 px) → avgpool → głowica `Dropout(0.4) → Linear(2048,512) → ReLU → BN1d → Dropout(0.3) → Linear(512,256) → ReLU → BN1d → Dropout(0.2) → Linear(256,10)`.
5. `softmax` i top-3. GUI pokazuje wynik jako „pewność w %”.

### 2.3 Zawartość checkpointu [Z REPO, odczytane]

| Klucz | Wartość |
|---|---|
| `epoch` | 100 |
| `test_acc` | 91.9625 |
| `train_acc` | 99.88 (README podaje 99.08) |
| `model` | 334 tensory, 24,69 M parametrów, 94,4 MiB |
| `optimizer` | AdamW: lr końcowe 1e-6, initial_lr 3e-4, weight_decay 0.01, **7900 kroków** (= 100 epok × 79 batchy po 64, czyli 5000 obrazów treningowych) |
| `history` | 100 epok: train_loss, train_acc, test_loss, test_acc |

Te dane są spójne z deklarowaną konfiguracją: AdamW, cosine LR do 1e-6, 100 epok, batch 64, trening wyłącznie na 5000 oznaczonych obrazach (bez 100 tys. nieoznaczonych). Dokładność 81,2% po 1. epoce potwierdza, że backbone był pretrenowany na ImageNet [OCENA na podstawie historii].

### 2.4 Zależności [Z REPO + ZMIERZONE]

- Wersje nie są przypięte (`torch>=1.12.0` itd.), a `predict_simple.py` używa `weights_only=` (wymaga torch ≥1.13), więc deklarowane minimum jest nieprawdziwe.
- `tk` w `requirements.txt`: na PyPI to pakiet **„TensorKit is a deep learning helper between Python and C++”** (tk 0.1.0, sprawdzone przez `pip download tk`). tkinter jest częścią instalacji Pythona i nie instaluje się go przez pip. Ten wpis instaluje obcy, niepotrzebny kod.
- Kod działa z najnowszym torch 2.15 / torchvision 0.29 (sprawdzone). `pretrained=False` wywołuje ostrzeżenie o przestarzałym API. `torch.load` bez `weights_only` (GUI) też działa, bo checkpoint ładuje się w trybie `weights_only=True`.

---

## 3. Technical Audit

| # | Problem | Lokalizacja | Wpływ | Waga |
|---|---|---|---|---|
| T1 | **Brak kodu treningowego** (`colab_training.py`) i dwóch narzędzi CLI, mimo że opisuje je dokumentacja | README.md („Project Structure”, „Usage”), PROJECT_STRUCTURE.md, docs/TRAINING.md | Trening jest nieodtwarzalny; nie da się zweryfikować augmentacji, podziału danych, seedów ani tego, czy nie było błędów | **Wysoka** |
| T2 | **Zbiór testowy służy jako walidacja.** Checkpoint „best” wybierano po `test_acc` („⭐ NOWY REKORD … Test Acc”) | docs/TRAINING.md (przykładowy log), docs/BENCHMARKS.md („Best epoch… highest validation accuracy”), `history` w checkpoincie | Wynik testowy jest formalnie optymistycznie obciążony; tu realnie o ≤0,3 pp, bo wybrana została ostatnia epoka | Średnia |
| T3 | **Liczby w dokumentacji niezgodne z pomiarami lub nieweryfikowalne:** CIFAR-10 87,3% (zmierzone 33,2%), blur −5,1% (zmierzone −67 pp), okluzja −8,4% (−24 pp), tabela per-class (np. precision „Monkey” 0,92, zmierzone 0,836), train acc 99,08% (checkpoint 99,88%), „best epoch 75” (checkpoint: 100), CPU i7 180 ms (zmierzone 21 ms na słabszym CPU), tabele dla RTX 3080/4090, koszty AWS/Azure, „Literature Average 80–85%”, „ResNet50 baseline 78,3%” bez źródeł | docs/BENCHMARKS.md, README.md („Performance by Class”, „Benchmarks”) | Dokumentacja wprowadza w błąd co do możliwości modelu; większości liczb nie da się wygenerować żadnym kodem z repo | **Wysoka** |
| T4 | `tk` w requirements instaluje niezwiązany pakiet „TensorKit” | requirements.txt, linia 11 | Ryzyko łańcucha dostaw, zbędny kod obcego autora | Średnia |
| T5 | Brak testów automatycznych; `test_gui.py` jedynie importuje moduły i otwiera okno | test_gui.py | Regresje (np. zmiana preprocessingu) nie zostaną wykryte | Średnia |
| T6 | Brak mechanizmu odrzucania lub klasy „nieznane”; softmax pokazywany jako „pewność %”; label smoothing 0,1 ogranicza maksimum do ~0,92, więc 90% w GUI to w praktyce „maksymalna pewność”, nawet dla szumu | gui_classifier.py `_classify_worker`, `display_results` | Użytkownik dostaje pewne odpowiedzi dla obrazów bez żadnego z 10 obiektów | Średnia (produktowo wysoka) |
| T7 | `Resize((96,96))` zniekształca proporcje i mocno zmniejsza duże zdjęcia; ResNet-50 na 96 px daje mapę cech 3×3 | gui_classifier.py `load_model`, predict_simple.py | Utrata szczegółów, podatność na rozmycie i niską rozdzielczość (patrz sekcja 6.3) | Średnia |
| T8 | Definicja architektury skopiowana w 2 plikach i w docs/API.md; brak wspólnego modułu | gui_classifier.py:16–36, predict_simple.py:10–22 | Ryzyko rozjechania się definicji i ciche błędy ładowania | Niska |
| T9 | Ścieżka `'best_model_STL10.pt'` względna wobec bieżącego katalogu | gui_classifier.py `load_model`, predict_simple.py:30 | Uruchomienie spoza katalogu repo kończy się błędem | Niska |
| T10 | `predict_simple.py` wykonuje ładowanie modelu na poziomie modułu (brak `if __name__ == "__main__"`) | predict_simple.py | Nie da się go zaimportować jako biblioteki | Niska |
| T11 | Checkpoint zawiera stan optymalizatora (188 MiB z 283 MiB) | best_model_STL10.pt | 3× większy plik do pobrania i wolniejszy start | Niska |
| T12 | GUI ma na sztywno wpisane „Accuracy: 91.96%”; README obiecuje drag-and-drop, którego nie ma | gui_classifier.py (subtitle), README „Features” | Kosmetyczne, ale obniża wiarygodność | Niska |
| T13 | Normalizacja statystykami STL-10 zamiast ImageNet przy backbonie z ImageNet | jw. | Przy pełnym fine-tuningu efekt niewielki [OCENA] | Info |

**Co jest poprawne [ZMIERZONE/Z REPO]:**
- Architektura ładuje się z `strict=True` bez brakujących i nadmiarowych kluczy.
- Mapowanie klas jest poprawne: kolejność `CLASSES` = kolejność etykiet STL-10 1..10. Sprawdzone wizualnie i potwierdzone wynikiem 92%.
- Preprocessing inferencji jest zgodny z deklarowanym preprocessingiem testowym.
- `model.eval()` jest wywoływane. W trybie eval wynik nie zależy od wielkości batcha (maks. różnica 1,4e-6). Bez `eval()` batch 1 rzuca `ValueError` z BatchNorm1d, ale kod repo tego błędu nie popełnia.
- Wyniki są deterministyczne (dwa przebiegi, różnica 0,0).
- Wybór funkcji straty (CE + label smoothing 0,1) i optymalizatora (AdamW + cosine) jest rozsądny [Z REPO/docs; OCENA].
- Klasy są idealnie zbalansowane (500/klasę w train, 800/klasę w test), więc niezbalansowanie nie stanowi problemu.

**Overfitting [ZMIERZONE + Z REPO]:** trafność na zbiorze treningowym (tryb eval, bez augmentacji) wynosi **100,00%** (5000/5000), na teście 91,96%. Luka 8 pp i rosnący do końca treningu train acc wskazują na umiarkowany overfitting. Test loss nie rośnie (0,74 na końcu), więc nie jest on szkodliwy w obrębie dystrybucji STL-10.

---

## 4. Dataset Audit

- **Zbiór:** oficjalny STL-10 (Coates i in.), obrazy 96×96 wycięte z ImageNet. Train: 5000 (500/klasę), test: 8000 (800/klasę) [ZMIERZONE na pobranych plikach binarnych].
- **Własnych danych w repo brak** (`.gitignore` ignoruje `data/`, `train_images/`, `test_images/`). Nie da się więc zbadać ewentualnych danych, na których autor testował „custom images 85–90%” (deklaracja z BENCHMARKS.md jest nieweryfikowalna).
- **Brak niezależnego zbioru walidacyjnego**: walidacją był zbiór testowy (T2).
- **Duplikaty train/test** [ZMIERZONE, `scripts/leakage_check.py`, `scripts/dup_detail.py`]: 0 duplikatów bajt-w-bajt. Podobieństwo pikselowe (32×32, uwzględnione odbicie poziome): 19 obrazów testowych ma niemal identyczną kopię w train (MAE < 10/255), a 66 ma bardzo podobny obraz (MAE < 20; przy ręcznej inspekcji to głównie ten sam kadr w innym przycięciu lub kolorze). Wszystkie 19 model klasyfikuje poprawnie. Usunięcie ich zmienia accuracy z 91,96% na 91,94%. **Wniosek: przeciek istnieje (to cecha samego STL-10, a nie błąd autora), ale wynik nie jest przez niego zawyżony w istotny sposób.** Podgląd: `results/neardup_top8.png`, `results/dup_band_30_46.png`.
- **Pokrywanie z ImageNet** [OCENA]: STL-10 pochodzi z ImageNet, a backbone był na nim pretrenowany. Część obrazów testowych mogła być widziana przez backbone w pretreningu (z innymi etykietami). To standardowa praktyka, ale osłabia argument o „generalizacji na niewidziane dane”. Nie da się tego zmierzyć bez list plików źródłowych.
- **Semantyka etykiet** [ZMIERZONE wizualnie]: klasa „cat” w STL-10 zawiera także dzikie koty (karakal, puma). Część błędów car/truck to przypadki niejednoznaczne (pick-up, kabina wozu strażackiego).

---

## 5. Testing Methodology

Wszystkie testy: CPU, `torch.set_num_threads(4)`, model w `eval()`, **dokładnie ten sam preprocessing co w `predict_simple.py`** (architektura i transformacja skopiowane 1:1 do `scripts/common.py`; repo nie było importowane ani modyfikowane). Seedy podane w skryptach. Komendy uruchamiane z katalogu z venv (`./venv/bin/python -I scripts/<skrypt>.py`).

| Test | Skrypt | Dane | Uwagi |
|---|---|---|---|
| 0. Smoke test kodu repo | `cd repo && python predict_simple.py <img>` | 3 obrazy STL-10 + 1 CIFAR | Uruchomiony oryginalny skrypt |
| 1. STL-10 test, pełny | `eval_stl10.py` | 8000 obrazów | accuracy, P/R/F1, CM, top-k, NLL, ECE, bootstrap CI (2000×), hflip, abstencja |
| 2. Przeciek train/test | `leakage_check.py`, `dup_detail.py` | 5000 train + 8000 test | hash, podobieństwo pikselowe i cech, train acc |
| 3. Odporność | `robustness.py` | 4000 obrazów testowych (400/klasę, seed 0) | 24 zakłócenia nakładane na obraz 96×96 przed transformacją repo |
| 4. Inne zbiory / OOD / wiele obiektów | `cross_ood.py` | CIFAR-10 test (9000 + 1000 „frog”), Caltech-101 (1528 in-class + 2966 OOD), Imagewoof2-160 val (3929 psów), 301 obrazów syntetycznych, 1000 kompozycji 2 obiektów | Mapowanie klas w skrypcie |
| 5. Wydajność | `perf.py` (uruchomiony bez innych procesów) | losowe tensory 3×96×96 i obraz 640×480 | latencja (mediana/p95), przepustowość, RSS, FLOPs, determinizm |

Źródła danych: STL-10 z oficjalnego `ai.stanford.edu/~acoates/stl10/` (archiwum czytane strumieniowo; zapisane tylko pliki train/test, ok. 360 MB, bez 100 tys. obrazów nieoznaczonych). CIFAR-10, Caltech-101 i Imagewoof z publicznego mirrora fast.ai na S3. Łącznie pobrano ok. 0,9 GB.

**Czego nie robiono:** żadnego treningu ani fine-tuningu, żadnych zmian w repo, żadnych pomiarów na GPU (brak GPU).

---

## 6. Measured Results

### 6.1 STL-10 — oficjalny zbiór testowy (8000) [ZMIERZONE]

| Metryka | Wartość | Deklaracja w repo |
|---|---|---|
| Accuracy (top-1) | **91,96%** (95% CI 91,37–92,56) | 91,96% ✅ |
| Top-3 | 97,94% | 98,5% ❌ (różnica 0,6 pp) |
| Top-5 | 99,13% | 99,2% ≈ |
| Macro F1 | 0,9196 | — |
| NLL | 0,369 | — |
| ECE (15 binów) | 0,063 | — |
| Średnia pewność: trafne / błędne | 0,896 / 0,758 | — |
| Accuracy na odbiciu poziomym | 91,54%; zgodność z oryginałem tylko **94,1%** | — |
| TTA (oryginał + odbicie) | 92,39% | — |

**Per-class (zmierzone vs README):**

| Klasa | Precision (zm.) | Recall (zm.) | F1 (zm.) | README P / R |
|---|---|---|---|---|
| airplane | 0,949 | 0,950 | 0,949 | 0,94 / 0,93 |
| bird | 0,913 | 0,939 | 0,925 | 0,89 / 0,91 |
| car | 0,948 | 0,953 | 0,950 | 0,95 / 0,94 |
| cat | 0,898 | **0,851** | 0,874 | 0,88 / 0,87 |
| deer | 0,961 | 0,900 | 0,930 | 0,91 / 0,92 |
| dog | 0,882 | **0,841** | **0,861** | 0,90 / 0,89 |
| horse | 0,918 | 0,928 | 0,923 | 0,93 / 0,95 |
| monkey | **0,836** | 0,948 | 0,888 | 0,92 / 0,91 |
| ship | 0,957 | 0,956 | **0,957** | 0,95 / 0,96 |
| truck | 0,945 | 0,931 | 0,938 | 0,93 / 0,92 |

Tabela w README nie odpowiada temu checkpointowi (największe różnice: precision „monkey” −8,4 pp, recall „dog” −4,9 pp).

**Macierz pomyłek** (wiersz = prawda, kolumna = predykcja; `results/confusion_stl10.png`):

```
          air  bird  car  cat deer  dog horse monk ship truck
airplane  760   10    5    0    0    0    4    1   10   10
bird        4  751    1    9    2    4    1   26    2    0
car         7    2  762    1    0    0    4    0    3   21
cat         0   14    0  681   12   45    8   40    0    0
deer        1   14    1   21  720   13   16   14    0    0
dog         4    8    0   22    7  673   29   56    1    0
horse       3    7    5    4    5   21  742   11    0    2
monkey      0   15    0   15    3    6    3  758    0    0
ship       17    1    4    3    0    0    0    0  765   10
truck       5    1   26    2    0    1    1    1   18  745
```

**Selektywna predykcja (abstencja poniżej progu pewności):**

| Próg | Pokrycie | Accuracy na przyjętych |
|---|---|---|
| 0,5 | 98,4% | 92,8% |
| 0,7 | 95,6% | 94,2% |
| 0,8 | 93,6% | 95,0% |
| 0,9 | 77,9% | 96,6% |

W obrębie STL-10 pewność niesie więc użyteczną informację. Poza STL-10 już nie (6.5).

### 6.2 Trening vs test [ZMIERZONE + Z REPO]

| | Wartość |
|---|---|
| Train acc (eval, bez augmentacji, 5000 obr.) | **100,00%** |
| Train acc z historii (augmentacja, tryb train) | 99,88% |
| Test acc | 91,96% |
| Epoka z najlepszym test acc | 100 (ostatnia); wcześniejsze rekordy: 73, 74, 75, 77, 83, 87, 89 |
| Test acc, ostatnie 20 epok | 91,23–91,96%, odch. std. 0,17 pp |

### 6.3 Odporność (4000 obrazów STL-10 test) [ZMIERZONE]

| Warunek | Accuracy | Δ vs czyste | Śr. pewność | Najczęstsza predykcja (udział) |
|---|---|---|---|---|
| czyste | 91,73% | — | 0,884 | monkey (11%) |
| szum Gaussa σ=10 | 88,85% | −2,9 | 0,877 | |
| szum Gaussa σ=25 | 77,85% | −13,9 | 0,854 | cat (17%) |
| szum Gaussa σ=50 | **41,33%** | −50,4 | 0,825 | **cat (49%)** |
| rozmycie r=1 | 73,82% | −17,9 | 0,838 | |
| rozmycie r=2 | **24,50%** | **−67,2** | 0,788 | **bird (69%)** |
| JPEG q=30 | 88,02% | −3,7 | 0,877 | |
| JPEG q=10 | 79,57% | −12,2 | 0,855 | |
| rozdzielczość 48→96 | 62,35% | −29,4 | 0,812 | bird (22%) |
| rozdzielczość 32→96 | 51,32% | −40,4 | 0,787 | bird (34%) |
| rozdzielczość 24→96 | **22,55%** | −69,2 | 0,793 | **bird (75%)** |
| ciemno (jasność ×0,4) | 89,88% | −1,9 | 0,882 | |
| bardzo ciemno (×0,2) | 83,67% | −8,1 | 0,855 | |
| prześwietlenie (×1,8) | 89,08% | −2,7 | 0,876 | |
| niski kontrast (×0,3) | 86,15% | −5,6 | 0,874 | |
| niedoświetlenie (gamma 2,5) | 86,28% | −5,5 | 0,869 | |
| skala szarości | 89,52% | −2,2 | 0,881 | |
| okluzja 25% (szary kwadrat) | 67,47% | −24,3 | 0,817 | truck (21%) |
| okluzja 50% | 39,85% | −51,9 | 0,741 | truck (34%) |
| zbliżenie (środkowe 60%) | 68,47% | −23,3 | 0,837 | monkey (20%) |
| rotacja 15° | 88,15% | −3,6 | 0,881 | |
| rotacja 45° | 55,70% | −36,0 | 0,830 | |
| rotacja 90° | 47,83% | −43,9 | 0,780 | |
| rotacja 180° | 51,62% | −40,1 | 0,805 | |
| odbicie pionowe | 51,98% | −39,8 | 0,802 | |

Podgląd zakłóceń: `results/robustness_examples.png`. Interpretacja w sekcji 7.

### 6.4 Inne zbiory danych (generalizacja między domenami) [ZMIERZONE]

| Zbiór | N | Accuracy | Śr. pewność | Uwagi |
|---|---|---|---|---|
| **CIFAR-10 test** (9 wspólnych klas, 32 px → 96) | 9000 | **33,17%** | 0,776 | Deklaracja w BENCHMARKS.md: **87,3%**. 53% wszystkich predykcji to „bird”. Recall: car 5,9%, dog 10,8%, ship 10,9%, bird 77,4% |
| Caltech-101, 11 kategorii mapowanych na klasy STL | 1528 | 82,26% | 0,869 | airplanes 92,0%; ferry 95,5%; schooner 87,3%; ketch 80,7%; dalmatian 88,1%; rooster 87,8%; pigeon 86,7%; flamingo 70,1%; ibis 70,0%; **car_side 44,7%** (35% → „airplane”); **emu 20,8%** |
| Imagewoof2-160 val (10 ras psów → „dog”) | 3929 | **63,91%** | 0,824 | Błędne: monkey 399, horse 309, cat 308, deer 149, bird 146 |
| CIFAR-10 „frog” (brak takiej klasy) | 1000 | — | — | → cat 39%, bird 24%, monkey 23%, deer 13% |

Uwaga: Imagewoof i Caltech to w dużej mierze zdjęcia z ImageNet lub o podobnym charakterze, czyli to najbardziej przyjazny scenariusz. CIFAR-10 łączy zmianę domeny i bardzo niską rozdzielczość. Jego wynik jest spójny z testem „rozdzielczość 32→96” na samym STL-10 (51%) [OCENA: główną przyczyną jest rozdzielczość, a nie sama domena].

### 6.5 Obrazy spoza 10 klas — czy model „odmawia”? [ZMIERZONE]

| Zbiór | N | Śr. max-softmax | Pewność > 0,5 | Pewność > 0,9 | AUROC (MSP, vs STL-10 test) |
|---|---|---|---|---|---|
| Caltech-101: 39 kategorii przedmiotów, scen i twarzy (krzesła, laptopy, zegarki, pizza, pagody…) | 2966 | 0,762 | **85,5%** | **38,3%** | **0,672** |
| Szum losowy RGB | 200 | 0,902 | 100% | **99%** (wszystkie → „cat”) | 0,722 |
| Jednolite kolory | 100 | 0,514 | 45% | 2% | 0,968 |

Model nie ma klasy „inne”, a jego pewność słabo odróżnia obrazy z i spoza zbioru klas. Dla szumu zwraca niemal maksymalną możliwą pewność (przy label smoothing 0,1 sufit wynosi ~0,92).

### 6.6 Wiele obiektów na obrazie [ZMIERZONE]

1000 kompozycji: dwa obrazy testowe różnych klas obok siebie (192×96, przeskalowane przez repo do 96×96).

| Metryka | Wynik |
|---|---|
| Top-1 to jedna z dwóch obecnych klas | 80,2% |
| Top-2 = dokładnie obie klasy | 43,9% |
| Śr. pewność top-1 | 0,754 (25% przypadków > 0,9) |

Jako klasyfikator jednoetykietowy model nie jest w stanie poprawnie opisać sceny z wieloma obiektami. W 20% przypadków wskazuje klasę, której na obrazie nie ma.

### 6.7 Smoke test oryginalnego skryptu repo [ZMIERZONE]

```
$ cd Object-Recognition && python predict_simple.py smoke_0_horse.png
1. horse 90.30%   2. truck 1.25%   3. dog 1.25%
$ python predict_simple.py smoke_3_airplane.png  → airplane 91.04%
$ python predict_simple.py smoke_4_cat.png       → cat 73.88%, dog 13.93%
$ python predict_simple.py cifar10/test/automobile/0001.png → cat 42.31%, bird 36.12%  (błąd)
```

Skrypt działa poprawnie technicznie. GUI nie dało się uruchomić w kontenerze (brak tkinter i wyświetlacza); jego ścieżka inferencji jest identyczna z `predict_simple.py` (porównanie kodu).

---

## 7. Error Analysis

**Najczęstsze pomyłki na STL-10 [ZMIERZONE]:** dog→monkey (56), cat→dog (45), cat→monkey (40), dog→horse (29), truck→car (26), bird→monkey (26), dog→cat (22), car→truck (21).

1. **„Monkey” jako klasa-zlew.** Model przewiduje „monkey” 907 razy przy 800 prawdziwych przypadkach (precision 0,836). Psy, koty, ptaki i jelenie o nietypowej pozie lub sierści trafiają do „monkey”. To samo widać na Imagewoof (399 psów → monkey) i na zdjęciach spoza klas (464 z 2966 → monkey).
2. **Zwierzęta czworonożne (cat/dog/horse/deer)** odpowiadają za większość błędów. Recall cat 85%, dog 84%. Przyczyna [OCENA]: drobne różnice, które przy 96 px i mapie cech 3×3 łatwo zgubić.
3. **Pojazdy car↔truck i ship↔airplane** to w znacznej części przypadki niejednoznaczne (pick-upy, fragmenty pojazdów, statki w porcie z dźwigami); zob. `results/top_confident_errors.png`.
4. **Zbyt pewne błędy:** 371 z 643 błędów (58%) ma pewność > 0,8. Najbardziej pewne błędy mają 0,92, czyli maksimum osiągalne przy label smoothing.
5. **Systematyczne zapadanie się do jednej klasy przy zmianie statystyki obrazu:**
   - obraz gładki (rozmycie, niska rozdzielczość, CIFAR) → **„bird”** (do 75% predykcji). Hipoteza [OCENA]: model nauczył się kojarzyć gładkie, jednolite tło (niebo) z ptakami;
   - wysokoczęstotliwościowy szum → **„cat”** (49% przy σ=50, 100% dla czystego szumu). Hipoteza [OCENA]: tekstura futra;
   - szare kwadraty (okluzja) → **„truck”**.

   Wskazuje to, że model w dużej mierze opiera się na teksturze i statystyce niskiego poziomu, a nie na kształcie obiektu.
6. **Brak niezmienniczości na orientację:** rotacja 90°/180° i odbicie pionowe dają ~50%. Trening obejmował tylko ±15° i odbicie poziome. Nawet na samo odbicie poziome (które było w augmentacji) predykcja zmienia się w 5,9% przypadków.
7. **Słabe wyniki na „car_side” (Caltech)** wynikają ze zniekształcającego `Resize((96,96))`: bardzo szerokie, często czarno-białe zdjęcia aut z boku po spłaszczeniu do kwadratu są mylone z samolotem (35%) [OCENA].

---

## 8. Performance Analysis [ZMIERZONE, `perf.py`, Xeon 2,1 GHz, 4 vCPU, FP32]

| Metryka | Wartość |
|---|---|
| Parametry | 24,69 M |
| Koszt obliczeń | 0,75 GMAC (1,50 GFLOP) na obraz 96×96 |
| Plik checkpointu | 283,0 MiB (model 94,4 MiB + optymalizator 188,4 MiB) |
| Czas ładowania modelu | 0,71 s |
| Przyrost RSS po załadowaniu | 276 MiB |
| Szczytowe RSS (przy batchu 64) | 1143 MiB |

| Batch | Mediana [ms] | p95 [ms] | ms/obraz | obrazy/s |
|---|---|---|---|---|
| 1 | 21,3 | 25,1 | 21,3 | 47 |
| 8 | 69,5 | 79,3 | 8,7 | 115 |
| 32 | 271,6 | 291,5 | 8,5 | 118 |
| 64 | 596,4 | 623,0 | 9,3 | 107 |
| 1 (1 wątek) | 38,1 | — | 38,1 | 26 |
| end-to-end 640×480 (preprocessing + model, batch 1) | 24,5 | — | — | ~41 |

Deklaracja z BENCHMARKS.md „CPU i7-10700K, batch 1: 180 ms” jest ~8× gorsza od pomiaru na słabszym procesorze, a pozostałych liczb (T4, RTX 3080/4090) nikt nie mógł zmierzyć kodem z repo. Wydajność **nie jest** problemem tego modelu: niska rozdzielczość wejścia czyni go szybkim. GPU nie było dostępne, więc nie mierzyłem jego wykorzystania.

---

## 9. Critical Assessment

| Obszar | Ocena |
|---|---|
| **1. Jakość implementacji** | Ścieżka inferencji jest prosta i poprawna (zweryfikowane: strict load, mapowanie klas, eval, determinizm). Repo jest jednak niekompletne: brak treningu, brak testów, zduplikowana definicja modelu, błędny wpis w requirements, ścieżki zależne od bieżącego katalogu. |
| **2. Architektura** | Standardowy, sensowny wybór: ResNet-50 z ImageNet, fine-tuning, MLP z BN i dropoutem, AdamW, cosine, label smoothing. Słabości: wejście 96 px dla sieci projektowanej pod 224 px, zniekształcający resize, brak odrzucania. Głowica MLP jest prawdopodobnie zbędnie rozbudowana [OCENA]. Nic tu nie jest „state-of-the-art”, wbrew README. |
| **3. Dane** | STL-10 to uznany, zbalansowany benchmark. Problemy: tylko 5000 obrazów treningowych, brak zbioru walidacyjnego (test użyty do selekcji), nieliczne duplikaty train/test (pomijalne), możliwe pokrycie z pretreningiem ImageNet. |
| **4. Skuteczność** | 91,96% na STL-10 jest rzetelne i przyzwoite jak na baseline z transfer learningiem w 96 px. To jednak wynik jednego benchmarku w idealnych warunkach. |
| **5. Generalizacja** | Słaba. CIFAR-10 33%, psy z Imagewoof 64%, rozmycie, niska rozdzielczość, okluzja i rotacje powodują spadki o 24–69 pp, a model przy tym pozostaje pewny siebie. |
| **6. Wydajność** | Dobra: 21 ms na obraz na CPU, ~118 obr./s w batchu. Minus to plik 3× większy niż potrzeba. |
| **7. Stabilność i niezawodność** | Deterministyczny i niezależny od wielkości batcha. Niestabilny względem drobnych zmian wejścia (odbicie poziome zmienia 5,9% predykcji). Pewność nie ostrzega przed błędem poza STL-10. |
| **8. Gotowość praktyczna** | Niska: brak klasy „inne” i progu odrzucenia, brak testów, brak monitoringu, dokumentacja z niezgodnymi liczbami. |

### Bezpośrednie odpowiedzi

- **Czy model jest dobry?** Jako rozwiązanie benchmarku STL-10 jest poprawny i przeciętnie dobry (~92%). Jako ogólny „model do rozpoznawania obiektów” nie jest dobry: poza warunkami benchmarku jego skuteczność gwałtownie spada.
- **Jakie są jego rzeczywiste możliwości?** Rozpoznaje 10 klas na wyraźnych, wycentrowanych, kolorowych zdjęciach podobnych do ImageNet/STL-10, z dokładnością ok. 92% (96,6% jeśli odrzucić 22% najmniej pewnych). Na zdjęciach rozmytych, małych, zasłoniętych lub obróconych, na scenach z wieloma obiektami i na obiektach spoza 10 klas działa źle albo losowo, i to z wysoką pewnością.
- **Czy wyniki są wiarygodne?** Główny wynik 91,96% tak: niezależnie odtworzyłem go co do setnej części procenta. Wiele innych liczb z README i BENCHMARKS.md nie jest wiarygodnych: są sprzeczne z pomiarem (CIFAR-10, odporność, tabela per-class, train acc, best epoch, CPU latency) albo nie mają za sobą żadnego kodu.
- **Czy architektura i implementacja są dobrze zaprojektowane?** Architektura jest poprawna, ale nie zoptymalizowana pod problem (96 px, brak odrzucania). Implementacja inferencji jest poprawna. Projekt jako całość jest niekompletny: brak treningu i testów, dokumentacja nie odpowiada zawartości repo.
- **Eksperymenty czy praktyka?** Obecnie wyłącznie eksperymenty i nauka. Potencjał praktyczny istnieje dopiero po zmianach z sekcji 11 (rozdzielczość, augmentacje, odrzucanie, rzetelna walidacja), a nawet wtedy tylko dla zamkniętego zbioru 10 klas.
- **Największe ograniczenia:** (1) brak odporności na rozdzielczość, rozmycie, okluzję i orientację; (2) brak mechanizmu „nie wiem”; (3) jedna etykieta na obraz zamiast detekcji; (4) tylko 10 klas i 5000 obrazów treningowych; (5) nieodtwarzalny trening.
- **Co najbardziej ogranicza skuteczność?** Moim zdaniem [OCENA, poparta testami z 6.3/6.4] głównie **rozdzielczość 96 px wraz ze zniekształcającym resize** oraz **mały zbiór treningowy z wąskimi augmentacjami**. Model uczy się skrótów teksturowych (gładko → bird, szum → cat), które działają na STL-10, ale nie przenoszą się na inne dane.

---

## 10. Limitations

- **Brak GPU:** nie zmierzyłem latencji ani wykorzystania GPU. Liczby GPU z dokumentacji pozostają niezweryfikowane (nie twierdzę, że są fałszywe, tylko że nie da się ich odtworzyć kodem z repo).
- **Brak skryptu treningowego:** nie mogłem zweryfikować augmentacji, seedów ani podziału danych. Konfigurację treningu znam tylko z dokumentacji i z checkpointu. Nie odtwarzałem treningu (byłby kosztowny i wymagałby Twojej zgody).
- **GUI** nie zostało uruchomione (brak tkinter i ekranu w kontenerze). Jego ścieżka inferencji jest identyczna z przetestowanym `predict_simple.py`.
- **Testy oświetlenia, okluzji i rotacji są syntetyczne** (transformacje rzeczywistych obrazów STL-10), a nie zdjęciami z prawdziwych trudnych warunków. Okluzja to szary kwadrat, a nie realny obiekt zasłaniający.
- **Testy między zbiorami** mają własne różnice domeny (np. CIFAR = 32 px). Mierzą przydatność modelu w praktyce, ale nie izolują jednej przyczyny.
- **Brak własnych danych autora** („custom images 85–90%”), więc tej deklaracji nie dało się sprawdzić.
- **Pokrycie STL-10 z pretreningiem ImageNet** nie zostało zmierzone (brak list źródłowych).
- Test odporności użył 4000 z 8000 obrazów (dla czasu obliczeń na CPU). Czysta trafność na tej próbce (91,73%) jest zgodna z pełnym zbiorem (91,96%).
- Metryki detekcji (mAP, IoU, ramki) **nie mają zastosowania**: model jest klasyfikatorem i nie zwraca lokalizacji.

---

## 11. Recommendations (według priorytetu)

1. **[Krytyczne] Uczciwość i odtwarzalność:** dodać do repo skrypt treningowy z seedem i wersjami bibliotek; usunąć z README i BENCHMARKS.md liczby, których nie generuje żaden kod (CIFAR-10 87,3%, tabela odporności, tabele GPU, koszty chmur, „literature average”), albo zastąpić je wynikami z dołączonego skryptu ewaluacyjnego. Poprawić tabelę per-class i train acc.
2. **[Wysokie] Poprawna walidacja:** wydzielić zbiór walidacyjny z train (np. 10 oficjalnych foldów STL-10) i wybierać checkpoint po walidacji. Zbiór testowy uruchamiać raz.
3. **[Wysokie] Wyższa rozdzielczość wejścia:** sprawdzić skalowanie obrazów STL-10 do 160–224 px w treningu i inferencji oraz zastąpić `Resize((96,96))` przez `Resize(short_side) + CenterCrop`. Hipoteza [OCENA]: to najtańsza droga do wyraźnie wyższej trafności i lepszej odporności na niską rozdzielczość; wymaga eksperymentu.
4. **[Wysokie] Odporność:** rozszerzyć augmentacje o rozmycie, szum, downscale-upscale, RandomErasing/Cutout, ewentualnie AugMix lub RandAugment. Dodać do CI test odporności (np. skrypt `robustness.py` z tego audytu) z progami regresji.
5. **[Wysokie dla zastosowań] Odrzucanie i kalibracja:** dodać próg pewności z odpowiedzią „nie rozpoznano” (np. 0,9 daje 96,6% trafności przy 78% pokrycia na STL-10), kalibrację (temperature scaling na walidacji) oraz detektor OOD (energy score, Mahalanobis albo jawna klasa „inne” trenowana na negatywach). Nie pokazywać w GUI softmaxu jako „pewności %” bez kalibracji.
6. **[Średnie] Wykorzystanie 100 tys. obrazów nieoznaczonych STL-10** (pseudo-labeling, FixMatch, SSL), do czego ten zbiór został zaprojektowany.
7. **[Średnie] Inżynieria:** jeden moduł `model.py` z architekturą i transformacjami; ścieżka do wag liczona względem `__file__` albo przekazywana argumentem; `if __name__ == "__main__"`; usunąć `tk` z requirements i przypiąć wersje; zastąpić `pretrained=False` przez `weights=None`; dodać testy jednostkowe (kształty, mapowanie klas, determinizm) i test ewaluacyjny.
8. **[Niskie] Dystrybucja:** publikować same wagi (`state_dict`, 94 MiB, ewentualnie FP16 47 MiB lub ONNX) zamiast pełnego checkpointu z optymalizatorem (283 MiB).
9. **[Zależnie od celu] Jeśli celem jest „rozpoznawanie obiektów” w scenach:** potrzebny jest model detekcji (np. Faster R-CNN lub DETR z COCO) albo przynajmniej klasyfikator wieloetykietowy. Obecna architektura tego nie umożliwia.

---

## Final Verdict

| Kategoria | Ocena (1–10) | Uzasadnienie (dowody) |
|---|---|---|
| Jakość kodu | **3** | Inferencja poprawna i działa (smoke test, strict load), ale: brak treningu i 2 z 3 narzędzi CLI, brak testów, duplikacja definicji modelu, błędny `tk` w requirements, ścieżki zależne od CWD |
| Architektura modelu | **5** | Standardowy, poprawny transfer learning (ResNet-50 + MLP, AdamW, cosine, label smoothing); 96 px i zniekształcający resize ograniczają potencjał; brak OOD |
| Jakość danych | **5** | Uznany i zbalansowany benchmark; brak walidacji (test użyty do selekcji), mały zbiór treningowy, nieistotne duplikaty train/test, brak własnych danych |
| Skuteczność modelu | **6** | 91,96% zweryfikowane na pełnym teście STL-10 (CI 91,4–92,6); słabe klasy dog (F1 0,86) i cat (0,87); „monkey” jako klasa-zlew |
| Generalizacja | **2** | CIFAR-10 33% (deklarowane 87%), Imagewoof 64%, rozmycie r=2 24%, 24 px 23%, okluzja 25% → 67%, rotacje ~50%; szum → „cat” z 90% pewności |
| Wydajność | **7** | 21 ms/obraz (batch 1) i 118 obr./s (batch 32) na 4 vCPU, 0,75 GMAC; minus za checkpoint 283 MiB z balastem optymalizatora |
| Gotowość produkcyjna | **2** | Brak odrzucania i kalibracji poza dystrybucją, brak testów i odtwarzalności, dokumentacja z niezgodnymi liczbami, GUI z wpisaną na sztywno metryką |

### Ocena ogólna: **4 / 10**

To nie jest średnia arytmetyczna. Rdzeń, czyli wytrenowany model, robi dokładnie to, co deklaruje autor w głównej liczbie: **91,96% na STL-10 jest prawdziwe i odtwarzalne**. To mocniejszy fundament niż w wielu podobnych projektach. Ocenę obniżają jednak trzy rzeczy, które dla pytania „jak dobry jest model w rzeczywistości” są ważniejsze niż wynik benchmarku:

1. poza warunkami STL-10 model zawodzi masowo i przy tym jest pewny siebie (sekcje 6.3–6.5);
2. dokumentacja przypisuje modelowi zdolności, których pomiar nie potwierdza (m.in. CIFAR-10 87,3% → 33,2%, blur −5,1% → −67 pp);
3. projekt nie zawiera kodu, którym można by odtworzyć trening lub deklarowane benchmarki.

Model jest dobrym punktem wyjścia do nauki i dalszych eksperymentów. Nie jest gotowym narzędziem do rozpoznawania obiektów w praktyce.

---

### Załączniki (w katalogu obok raportu)

- `scripts/common.py`: architektura i preprocessing skopiowane 1:1 z repo, loader STL-10
- `scripts/eval_stl10.py`, `leakage_check.py`, `dup_detail.py`, `robustness.py`, `cross_ood.py`, `perf.py`, `stream_stl10.py`, `stream_stl10_train.py`
- `results/*.json`: surowe wyniki każdego testu; `results/*.log`: wyjście konsoli
- `results/confusion_stl10.png`, `top_confident_errors.png`, `robustness_examples.png`, `neardup_top8.png`, `dup_band_30_46.png`, `sample_test_strip.png`

Odtworzenie (Linux, Python ≥3.10):

```bash
python -m venv venv && ./venv/bin/pip install torch torchvision scikit-learn matplotlib psutil
git clone https://github.com/freeknowledge2/Object-Recognition && (cd Object-Recognition && git lfs pull)
# dane STL-10 (tylko train/test, przerywa przed 100k nieoznaczonych):
curl -sS https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz | ./venv/bin/python scripts/stream_stl10.py data/stl10
curl -sS https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz | ./venv/bin/python scripts/stream_stl10_train.py data/stl10
# CIFAR-10 / Caltech-101 / Imagewoof: https://s3.amazonaws.com/fast-ai-imageclas/{cifar10,caltech_101,imagewoof2-160}.tgz
./venv/bin/python scripts/eval_stl10.py   # itd. (ścieżki ustawione w common.py: REPO, data/)
```

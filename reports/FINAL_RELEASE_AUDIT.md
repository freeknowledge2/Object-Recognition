# FINAL RELEASE AUDIT — release_v1 (`convnext_t160_degr_mixup_re_s42_v1`)

**Data:** 2026-12-15
**Gałąź:** `experiment/model-rebuild`, commit `38e13eb` (`main` nietknięty, PR nie został otwarty)
**Zakres:** weryfikacja raportów i artefaktów. Podczas audytu nie zmieniono wag, konfiguracji, zamrożonego modelu, progu ani żadnego pliku w `release/`. Nie było też ponownego dostępu do testu STL-10.
**Konwencja:** **[Z]** oznacza fakt zmierzony lub sprawdzony w tym audycie (z podaniem źródła). **[W]** oznacza wniosek albo ocenę, której nie da się bezpośrednio zmierzyć.

---

## 1. Status finalnego testu STL-10

- **[Z]** `reports/test_access_log.jsonl` zawiera dla manifestu `convnext_t160_degr_mixup_re_s42_v1` dokładnie dwa wpisy. Pierwszy to `started` o 02:45:14 UTC z SHA `eac2baa6…`, drugi to `completed` o 02:55:42 UTC. Innych wpisów dla nowych modeli nie ma.
- **[Z]** `reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json`, pole `new_model.stl10_test`:
  - `n = 8000`;
  - macierz pomyłek sumuje się do 8000, a każdy wiersz do 800 (10 klas × 800);
  - przekątna to 7910, więc 7910/8000 = **0,98875**, co jest identyczne z polem `accuracy`;
  - 95% CI z bootstrapu (1000 próbek) wynosi [0,98625; 0,990875].
- **[Z]** Log Kaggle (`or-final-test` v2) kończy się linią `new: 0.98875 [0.98625, 0.990875] original: 0.919625`, a krok testu zakończył się `[exit 0 after 637s]`.
- **[Z]** Wcześniejsza próba (v1, 02:38 UTC) przerwała się na `cp` do nieistniejącego katalogu `checkpoints/`, zanim uruchomiono `final_test.py`. Log v1 nie zawiera żadnego wpisu dostępu ani wyniku. Fakt ten jest ujawniony w `evaluation_report.md`.
- **[Z]** Dane testowe na Kaggle zostały pobrane na nowo z oficjalnego źródła. `final_test.py` nie sprawdza ich SHA-256 (ograniczenie, zob. §11). Dowód pośredni: oryginalny model uzyskał na Kaggle dokładnie **0,919625**. To ten sam wynik co w audycie Fazy 0 na lokalnych plikach o przypiętych hashach (`test_X.bin 5763f4f9…`, `test_y.bin fb12a578…`). Etykiety i obrazy byłyby więc identyczne. **[W]**: bardzo mało prawdopodobne, by inne dane dały identyczny wynik co do jednego obrazu.

**Werdykt:** wynik 98,88% pochodzi z jednego, zakończonego przebiegu na wszystkich 8000 obrazach testowych.

## 2. SHA-256 checkpointów

| Artefakt | SHA-256 | Weryfikacja |
|---|---|---|
| Finalny checkpoint (pełny stan treningu) `best.pt` z `F_degr_mixup_erasing_s42` | `eac2baa6ac04e8208a8f044f57664e2cd74e91512d6a8ce44b47a5fce6f2fd48` | **[Z]** zgodny z manifestem, z wpisem `started` w logu i z `sha256sum` w logu Kaggle |
| Wagi produkcyjne `release_v1/best_model.pt` (tylko `state_dict`) | `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe` | **[Z]** zgodny z `model_config.yaml`; wszystkie tensory identyczne (`torch.equal`) z `best.pt["model"]` |
| Wcześniejszy eksport tych samych wag `weights/F_degr_mixup_erasing_s42.pt` | `0838176204ff9fc2ffd3dd1d17ca82cfea1e30bbefe517804565863637b3aace` | **[Z]** tensory identyczne. Inny hash wynika z innej serializacji. To ten hash figuruje w manifeście jako `weights_only_sha256` |
| Oryginalny checkpoint `best_model_STL10.pt` = `checkpoints/baseline_original.pt` | `f49f430482d09bf778a3bac05e8bc5106ab8e145213abd860add4b08aa76db21` | **[Z]** identyczny z OID Git LFS i z `sha256sum` w logu Kaggle |

## 3. Mapowanie CIFAR-10 → STL-10 (9 klas)

Źródło: `datasets/external.py::CIFAR10_MAP`, sprawdzone w kodzie **[Z]**.

| CIFAR-10 | STL-10 (indeks) |
|---|---|
| airplane | airplane (0) |
| automobile | car (2) |
| bird | bird (1) |
| cat | cat (3) |
| deer | deer (4) |
| dog | dog (5) |
| horse | horse (6) |
| ship | ship (8) |
| truck | truck (9) |
| ~~frog~~ | wykluczona |

- **[Z]** Oficjalny zbiór testowy CIFAR-10 to 1000 obrazów na klasę, więc 9 × 1000 = **9000** obrazów. Ta sama liczba widnieje w raporcie.
- **Uzasadnienie wykluczenia:** STL-10 nie ma klasy „frog”. Model ma tylko 10 wyjść i nie może poprawnie sklasyfikować żaby, więc każda żaba liczyłaby się jako błąd z definicji. Odwrotnie, STL-10 ma klasę `monkey`, której nie ma w CIFAR-10. Wyjście `monkey` pozostaje możliwe i liczy się jako błąd.
- **[W]** CIFAR-10 ma rozdzielczość 32 px, którą powiększamy do 160 px. Ten test mierzy więc głównie odporność na niską rozdzielczość i przesunięcie domeny, a nie wyłącznie semantykę. CIFAR-10 nie pochodzi z ImageNetu (zbiór 80M Tiny Images), więc jest zewnętrznym sprawdzianem względem overlapu z §4.

## 4. Możliwy overlap STL-10 z pretreningiem ImageNet

- **[Z]** Oficjalna strona STL-10 (https://ai.stanford.edu/~acoates/stl10/, pobrana podczas audytu) mówi: *„Images were acquired from labeled examples on ImageNet.”*
- **[Z]** Backbone to torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, pretrenowany na ImageNet-1k (`models/factory.py`).
- **Niezweryfikowane:** w tym środowisku nie ma dostępu do ImageNetu, więc **nie da się policzyć**, ile obrazów testowych STL-10 występowało w zbiorze treningowym ImageNet-1k. Overlap jest możliwy, a nawet prawdopodobny. Nie jest zmierzony.
- **[Z]** Kontrola jakości danych (`reports/dataset_report.json`) wykazała 22 obrazy testowe STL-10 bliskie duplikatom obrazów z oznaczonego zbioru treningowego (cosinus ≥ 0,97 na miniaturach). Nawet gdyby wszystkie 22 były „darmowymi” trafieniami, accuracy bez nich wyniosłaby 7888/7978 = **98,87%**, czyli zmiana poniżej 0,02 pp.
- **[W]** Dowody, że wynik nie jest wyłącznie efektem pamięci pretreningu:
  - CIFAR-10, który nie pochodzi z ImageNetu, daje 91,2%, wobec 33,2% oryginału;
  - Caltech-101 in-class, również spoza ImageNetu, daje 96,6%, wobec 82,3%.
- **[W]** Imagewoof jest podzbiorem ImageNetu (część val pochodzi z ImageNet val), więc wynik 95,7% nie jest niezależny od pretreningu.
- **[W]** Liczby bezwzględne na STL-10 i Imagewoof mogą być zawyżone. Porównanie z oryginałem jest w tym sensie uczciwe: oryginał (ResNet-50) według audytu z 2026-12-14 również startował z wag ImageNet, co wywnioskowano z 81,2% po 1. epoce [W]. Bezwzględnej skali tego efektu nie znamy.

## 5. OOD: liczba obrazów, próg, macierz pomyłek

**Zbiory OOD [Z]** (`datasets/external.py`, `training/validate.py::synthetic_ood`):

| Zbiór | Liczba | Użycie |
|---|---|---|
| Caltech-101 OOD_VAL: 20 kategorii (accordion, barrel, camera, cellphone, chandelier, dollar_bill, ewer, headphone, laptop, metronome, revolver, scissors, stapler, strawberry, umbrella, wrench, Faces_easy, minaret, joshua_tree, lotus) | **1566** | wybór metody OOD i weryfikacja progu |
| Caltech-101 OOD_TEST: 19 innych kategorii (anchor, binocular, ceiling_fan, chair, cup, electric_guitar, grand_piano, lamp, menorah, pizza, saxophone, soccer_ball, stop_sign, sunflower, watch, yin_yang, pagoda, pyramid, bonsai) | **1400** | tylko Faza 7 |
| Syntetyczne, val (seed 0): 200 obrazów szumu jednostajnego i 100 jednolitych kolorów | 300 | walidacja |
| Syntetyczne, test (seed 123): ten sam generator | 300 | Faza 7 |

- **[Z]** Zbiory plików OOD_VAL i OOD_TEST są rozłączne (przecięcie 0). Kategorie są rozłączne z założenia, bo zbiór 39 kategorii podzielono na pozycje parzyste i nieparzyste.

**Metoda progu [Z]:**
- Wynik OOD to ujemna minimalna odległość Mahalanobisa cech przedostatniej warstwy do średnich klas. Używana jest wspólna kowariancja, dopasowana na 4500 obrazach treningowych.
- Próg wynosi −3689,76 i jest kwantylem 5% wyników na **500 obrazach walidacyjnych**, czyli zachowuje 95% obrazów in-distribution (`ood.pick_threshold`).
- Obrazy OOD nie wpływają na wartość progu. OOD_VAL posłużył do wyboru Mahalanobisa jako mechanizmu (AUROC 0,999 wobec MSP 0,991).
- Próg i temperatura zostały zapisane w manifeście (commit `b1c459b`) przed otwarciem testu.

**Wyniki OOD na teście [Z]:**

| OOD | MSP AUROC / FPR95 | Energy | Mahalanobis | Zaakceptowane przy zamrożonym progu |
|---|---|---|---|---|
| Caltech OOD_TEST (1400) | 0,995 / 1,7% | 0,998 / 1,1% | 0,999 / 0,0% | **0/1400 = 0,0%** (95% CI Cloppera-Pearsona 0–0,26%) |
| Syntetyczne (300) | 0,999 / 0,0% | 1,000 / 0,0% | 0,970 / 0,3% | 2/300 = 0,67% |

**Macierz pomyłek STL-10 test, nowy model [Z]** (wiersze: prawda, kolumny: predykcja; kolejność airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck):

```
airplane  795   0   0   0   0   0   0   0   2   3
bird        0 789   0   3   1   2   1   4   0   0
car         0   0 784   0   0   0   0   0   0  16
cat         0   0   0 779   2  18   0   1   0   0
deer        0   0   1   5 788   2   3   1   0   0
dog         0   0   0   5   0 791   2   2   0   0
horse       1   0   0   0   2   2 794   0   0   1
monkey      0   0   0   0   0   1   0 799   0   0
ship        3   0   0   0   0   0   0   0 797   0
truck       1   0   3   0   0   0   0   0   2 794
```

Główne błędy to car→truck (16) i cat→dog (18). Razem jest 90 błędów.

**Oryginalny model [Z]**, ta sama kolejność:

```
airplane  760  10   5   0   0   0   4   1  10  10
bird        4 751   1   9   2   4   1  26   2   0
car         7   2 762   1   0   0   4   0   3  21
cat         0  14   0 681  12  45   8  40   0   0
deer        1  14   1  21 720  13  16  14   0   0
dog         4   8   0  22   7 673  29  56   1   0
horse       3   7   5   4   5  21 742  11   0   2
monkey      0  15   0  15   3   6   3 758   0   0
ship       17   1   4   3   0   0   0   0 765  10
truck       5   1  26   2   0   1   1   1  18 745
```

## 6. Kalibracja: ECE, NLL, Brier

**Metodologia [Z]** (`evaluation/calibration.py`, `evaluation/classification.py`):
- **ECE:** 15 przedziałów o równej szerokości na pewności top-1. Wynik to średnia ważona |accuracy − średnia pewność|.
- **NLL:** średnia z −ln p(prawdziwa klasa), logarytm naturalny, ε = 1e-12.
- **Brier:** wieloklasowy, Σ_k (p_k − y_k)², uśredniony po obrazach (zakres 0–2).
- **Temperatura:** T = 0,567, dopasowana metodą LBFGS (minimalizacja NLL) **wyłącznie na 500 logitach walidacyjnych**, zapisana w manifeście przed testem.

**Wyniki na teście [Z]:**

| | Nowy (T = 0,567) | Oryginał (bez skalowania, T = 1) |
|---|---|---|
| ECE | **0,0050** | 0,0635 |
| NLL | **0,0425** | 0,3692 |
| Brier | **0,0185** | 0,1353 |

Ten sam model na zbiorach zewnętrznych (T = 0,567):

| Zbiór | ECE | NLL | Brier |
|---|---|---|---|
| CIFAR-10 | 0,052 | 0,341 | 0,140 |
| Caltech in-class | 0,018 | 0,144 | 0,057 |
| Imagewoof | 0,021 | 0,198 | 0,076 |

- **[W] Zastrzeżenie:** porównanie ECE nie jest symetryczne. Nowy model ma skalowanie temperaturą, a oryginał nie.
- Surowe (nieskalowane) ECE nowego modelu na teście **nie zostało zapisane**. Na walidacji wynosiło 0,041 dla seed 42.
- Uczciwe porównanie wymagałoby dopasowania T dla oryginału na tym samym zbiorze walidacyjnym. Nie zostało to zrobione.

## 7. Czy 95,4% coverage i 99,55% accuracy policzono na niezależnym zbiorze?

- **[Z]** Tak. Oba liczby pochodzą z `new_model.ood.*.abstention_frozen_threshold` w raporcie testu, czyli z oficjalnego testu STL-10 (8000 obrazów) z progiem zamrożonym z walidacji.
  - Coverage: 7633/8000 = **95,41%** (95% CI 94,93–95,86%).
  - Accuracy na zaakceptowanych: 7599/7633 = **99,55%** (95% CI 99,38–99,69%).
- **[Z]** Ani obrazy testowe, ani OOD_TEST nie miały wpływu na próg. Próg wyznaczono z 500 obrazów walidacyjnych, a temperatura nie ma wpływu na wynik Mahalanobisa.
- **[W]** Coverage 95,4% na teście jest zgodne z założonymi 95% (różnica w granicach szumu dla 500 obrazów walidacyjnych).

## 8. Powtarzalność dla trzech seedów

Przepis jest ten sam, różni się tylko seed. Wyniki są **wyłącznie na walidacji (500 obrazów)**, bo test uruchomiono jednorazowo tylko dla seed 42, zgodnie z regułą wyboru checkpointu ustaloną z góry. **[Z]**:

| Seed | Val acc [95% CI] | Macro-F1 | NLL @T | ECE (surowe / @T) | Brier @T | T | Odporność | Caltech MSP AUROC / FPR95 | Mahalanobis AUROC / FPR95 | Najlepsza epoka |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 (wydany) | 0,994 [0,986–1,000] | 0,994 | 0,022 | 0,041 / 0,007 | 0,012 | 0,567 | 0,947 | 0,991 / 3,2% | 0,999 / 0,13% | 20 |
| 1 | 0,990 [0,980–0,998] | 0,990 | 0,031 | 0,054 / 0,010 | 0,017 | 0,540 | 0,941 | 0,991 / 3,3% | 0,999 / 0,13% | 7 |
| 2 | 0,994 [0,986–1,000] | 0,994 | 0,030 | 0,044 / 0,005 | 0,013 | 0,604 | 0,945 | 0,990 / 3,8% | 0,999 / 0,26% | 16 |

- **[Z]** Rozrzut accuracy wynosi 0,4 pp (2 obrazy z 500), a rozrzut odporności 0,6 pp. Seed 42 jest najlepszy w odporności, ale wybrano go regułą zapisaną przed analizą („seed 42 wybranego przepisu”), a nie po wynikach.
- **[Z]** `release/build_release.py` na CPU (inny sprzęt i inna wersja torch niż trening na Kaggle) odtworzył te same wartości zagregowane: val accuracy 0,994 i coverage 0,950 (`release_check.json`). Nie porównywano predykcji obraz po obrazie.
- **[W]** Brak testu dla seedów 1 i 2 oznacza, że wariancji między seedami na teście nie znamy. Na walidacji accuracy mieści się w zakresie 99,0–99,4% (rozpiętość 0,4 pp, czyli 2 obrazy z 500), a odporność w zakresie 94,1–94,7% (0,6 pp). Nie ma podstaw, by przenosić tę skalę na test.

## 9. Kompletność model card, preprocessingu, konfiguracji i instrukcji inferencji

| Element | Status | Uwagi |
|---|---|---|
| `model_card.md` | ✓ zadanie, architektura, dane, przepis, preprocessing, wyjścia, wyniki, zastosowanie, ograniczenia | **Brakuje:** licencji wag (pochodne ImageNet-1k, warunki ImageNet ograniczają użycie komercyjne; kod repo jest na MIT), daty, kontaktu i kosztu obliczeń |
| `preprocessing.json` | ✓ resize krótszego boku do 160 (bicubic), center crop 160, ImageNet mean/std | zgodny z `eval_transform` **[Z]** |
| `model_config.yaml` | ✓ arch, head, img_size, T, próg, plik statystyk, hash wag | hash zgodny **[Z]** |
| `training_config.yaml`, `training_history.csv` | ✓ pełna konfiguracja (experiment `F_degr_mixup_erasing_s42`), historia 31 epok | **[Z]** |
| `class_mapping.json` | ✓ kolejność zgodna z `stl10.CLASSES` | test `test_release_metadata_consistent` **[Z]** |
| `ood_stats.npz` | ✓ średnie 10 × 768 i macierz precyzji 768 × 768 | **[Z]** |
| CLI `release/predict.py` | ✓ działa na CPU **[Z]** (uruchomiony na 2 obrazach) | wymaga modułów repo (`datasets`, `models`), nie jest samodzielnym skryptem; nie testowany na GPU |
| `release/reproduce_eval.py` | ✓ walidacja; `--test` loguje dostęp jako `reproduction` | nie uruchamiany na teście (celowo) |
| Testy | ✓ 18/18 przechodzi lokalnie, w tym 2 testy z prawdziwymi wagami | **[Z]** |
| `requirements-release.txt` | ✓ dokładne wersje dla CPU i dla Kaggle | — |
| Wagi | poza git (`.gitignore`), w `/mnt/project-files/.../release_v1/` i w prywatnym datasecie Kaggle | **Nierozstrzygnięte:** kanał dystrybucji (GitHub Release, LFS lub HF) |

**Błędy znalezione w dokumentacji:**
1. **[Z]** `evaluation_report.md` opisuje syntetyczne OOD jako „noise, textures, blank”. W rzeczywistości to 200 obrazów szumu jednostajnego i 100 jednolitych kolorów. **Tekstur nie ma.**
2. **[W]** Porównanie ECE w `evaluation_report.md` nie zaznacza wyraźnie w tabeli, że oryginał nie jest skalowany (jest to wspomniane tylko w nagłówku wiersza).

## 10. Prywatny dataset Kaggle `johnberret/or-frozen-model`

- **[Z]** `isPrivate: true` (metadane z API). Anonimowe zapytanie do API zwraca `403 Permission 'datasets.get' was denied`.
- **[Z]** Zawartość to 2 pliki, łącznie 582 MB:
  - `best.pt` (334 MB): klucze `model, optimizer, scheduler, scaler, epoch, global_step, best, config, history, rng, git_commit`;
  - `baseline_original.pt` (297 MB): klucze `epoch, model, optimizer, test_acc, train_acc, history`.
- **[Z]** Przeszukano oba pliki pod kątem sekretów:
  - brak tokenu Kaggle (porównanie bajtowe z tokenem) i ciągu `KGAT`;
  - brak ścieżek, adresów e-mail i długich napisów w metadanych.
- **[Z]** Repozytorium także zostało przeszukane: token nie występuje w żadnym commicie (`git grep` po `rev-list --all`).
- **[Z] Niepotrzebne dane:**
  - stan optymalizatora AdamW w `best.pt` (55,7 mln elementów, około 2/3 pliku) oraz stany RNG, scheduler i scaler. Do ewaluacji wystarczą wagi i `config`;
  - `baseline_original.pt` także zawiera stan optymalizatora, ale ten plik jest już publiczny w repo (Git LFS), więc nic nie ujawnia.
- **[W]** Brak sekretów. Dataset jest jednak większy niż potrzeba. Po scaleniu można go usunąć albo zastąpić wersją tylko z wagami. Nie jest on potrzebny nikomu poza powtórzeniem testu na Kaggle.

---

## Podsumowanie

### Potwierdzone fakty
- Wynik 98,88% [98,63–99,09] pochodzi z jednego zakończonego przebiegu na wszystkich 8000 obrazach. Checkpoint ma hash zgodny z manifestem zamrożonym przed testem.
- Oryginał na tych samych obrazach w tym samym przebiegu uzyskał 91,96%, co dokładnie odtwarza audyt Fazy 0.
- Hashe: finalny checkpoint `eac2baa6…`, wagi produkcyjne `3b4af95e…` (tensory identyczne), oryginał `f49f4304…`.
- Mapowanie CIFAR-10 obejmuje 9 klas (9000 obrazów), a „frog” jest wykluczona, bo nie ma odpowiednika w STL-10.
- OOD: 1400 obrazów Caltech OOD_TEST i 300 syntetycznych; próg wyznaczony wyłącznie na walidacji; 0/1400 obrazów OOD z Caltech przyjętych.
- Coverage 95,41% i selective accuracy 99,55% policzono na niezależnym teście.
- Kalibracja: ECE 0,005, NLL 0,043, Brier 0,019 (T z walidacji).
- Trzy seedy na walidacji: accuracy w zakresie 99,0–99,4% (rozpiętość 0,4 pp), odporność w zakresie 94,1–94,7% (0,6 pp).
- Odtworzenie wydanego modelu: tensory `best_model.pt` są identyczne (`torch.equal`) z wagami zamrożonego checkpointu. Ewaluacja na CPU (inny sprzęt i inna wersja torch niż na Kaggle) dała tę samą val accuracy (0,994, czyli 497/500) i to samo pokrycie przy progu (0,950, czyli 475/500) co przy zamrożeniu. **Nie porównywano** logitów, prawdopodobieństw ani predykcji obraz po obrazie, więc nie twierdzę, że wyniki są identyczne bit w bit.
- Dataset Kaggle jest prywatny i nie zawiera sekretów.

### Ograniczenia metodologiczne
1. Overlap STL-10 z pretreningiem ImageNet-1k jest prawdopodobny i **niezmierzony**, więc bezwzględne liczby na STL-10 i Imagewoof mogą być zawyżone.
2. Zbiór walidacyjny ma 500 obrazów i jest nasycony. Decyzje opierały się na różnicach rzędu ułamków punktu procentowego w odporności i kalibracji (średnie z 3 seedów).
3. Test uruchomiono tylko dla seed 42, więc wariancja na teście jest nieznana.
4. Porównanie ECE z oryginałem jest asymetryczne: nowy model ze skalowaniem temperaturą, oryginał bez.
5. Integralność danych testowych na Kaggle potwierdzono pośrednio (identyczny wynik oryginału), a nie przez sprawdzenie SHA w kodzie testu.
6. Syntetyczne OOD na walidacji i teście pochodzą z tego samego generatora (inne seedy), więc nie są niezależnym rozkładem.
7. Na tym zbiorze Mahalanobis jest słabszy od MSP (AUROC 0,970 wobec 0,999).
8. Odporność jest mierzona na zakłóceniach syntetycznych z tego samego rodzaju, co część augmentacji treningowych (blur, szum, JPEG, niska rozdzielczość). Wyniki dla tych grup są więc w części „in-distribution” względem treningu.

### Nierozwiązane problemy
1. Błąd w `evaluation_report.md`: opis syntetycznego OOD („textures”). Poprawka dotyczy wyłącznie dokumentacji.
2. Model card nie zawiera licencji wag (warunki ImageNet) ani daty i kontaktu.
3. Nie zdecydowano, jak dystrybuować wagi (GitHub Release, LFS lub HF). Po scaleniu `main` nie będzie zawierał wag nowego modelu.
4. CLI nie jest samodzielne (wymaga repo) i nie było testowane na GPU.
5. Przy wybranym progu ok. 4,6% obrazów in-distribution jest odrzucanych (zmierzone na teście: 367 z 8000). Z tego powodu np. pierwszy obraz walidacyjny (ptak, p = 0,993) dostaje „unknown”. To decyzja projektowa, ale użytkownik musi ją znać.
6. Dataset Kaggle zawiera zbędny stan optymalizatora. Warto go usunąć po zakończeniu prac.
7. Token Kaggle wklejony w czacie nadal wymaga rotacji.

### Rekomendacja: **MERGE**, pod warunkiem wcześniejszych poprawek w dokumentacji

Nie znaleziono niczego, co podważałoby wynik testu, jego jednorazowość, niezależność progu ani integralność checkpointu. Poprawa względem oryginału jest wielokrotnie większa niż wszystkie zidentyfikowane źródła niepewności:
- +6,9 pp accuracy (rozłączne CI);
- +26 pp odporności;
- +58 pp na CIFAR-10.

Przed scaleniem zalecam poprawki tylko w dokumentacji (bez zmian w wagach, konfiguracji i progu):
- punkty 1–2 z listy problemów;
- dopisanie w README sposobu pobrania wag.

Punkty 3–7 nie blokują scalenia kodu, ale powinny być zamknięte przed publicznym ogłoszeniem modelu.

---

## Status poprawek (dopisane 2026-12-15, po zatwierdzeniu przez właściciela)

Tylko dokumentacja; wagi, checkpointy, konfiguracje, próg OOD i kod modelu pozostały bez zmian. Test STL-10 nie był uruchamiany ponownie.

- §9, błąd 1: w `evaluation_report.md` poprawiono opis syntetycznego OOD (200 obrazów szumu jednostajnego i 100 jednolitych kolorów). Słowo „textures” usunięto.
- §9, błąd 2: w `evaluation_report.md` oznaczono porównanie ECE/NLL/Brier jako asymetryczne (T = 0,567 wobec braku skalowania).
- Model card: dodano datę, kontakt (GitHub repozytorium), pochodzenie wag (`IMAGENET1K_V1`) oraz rozdzielony status licencji. Status prawny wag po fine-tuningu oznaczono jako **wymagający weryfikacji prawnej**.
- README: dodano informację, że wag nowego modelu nie ma w repozytorium, oraz opis, co da się uruchomić bez nich.
- W tym raporcie poprawiono opis rozrzutu seedów (zakres 99,0–99,4%) i opis odtworzenia modelu (zamiast „bit w bit”).
- Kopie plików w `/mnt/project-files/object-recognition-rebuild/release_v1/` sprzed tych poprawek nie zostały nadpisane. Aktualna wersja dokumentacji znajduje się na gałęzi.

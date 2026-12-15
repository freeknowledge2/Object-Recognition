# PRE-MERGE AUDIT — PR #1 (`experiment/model-rebuild` → `main`)

**Data:** 2026-12-15
**PR:** https://github.com/freeknowledge2/Object-Recognition/pull/1 (otwarty, nie scalony)
**Audytowany stan:** `main` = `3a1b38dc7d9c84e013ee537510381da96cd34a1e`, gałąź PR = `27b48d92d356c45b73a88c98f148fe3961730383`
(16 commitów, 239 plików, +22 329 / −0, merge-base = `3a1b38d`).
**Zakres audytu:** tylko odczyt. Podczas audytu nie zmieniono kodu, wag, konfiguracji, progów ani historii Git; nic nie
zostało scalone, `main` nie był ruszany. Audyt przeprowadzono niezależnie od wątku, który zbudował PR.
**Po audycie** na gałąź dodano dwa commity: dokumentację (`d1e9163`) i ten raport. Ich kontrola jest w sekcji
[Ponowna kontrola po commicie dokumentacji](#ponowna-kontrola-po-commicie-dokumentacji). Werdykty punktów 1–9 dotyczą
commita `27b48d9`.

**Konwencja:** [Z] = zmierzone / sprawdzone w tym audycie, [W] = wniosek lub ocena.

## Podsumowanie

| # | Punkt | Wynik na `27b48d9` |
|---|---|---|
| 1 | 16 commitów względem `main` | **PASS** |
| 2 | 239 zmienionych plików i ich zasadność | **PASS** (z uwagami) |
| 3 | Sekrety, tokeny, prywatne dane, duże pliki | **PASS** (z uwagami) |
| 4 | Git LFS dla `checkpoints/baseline_original.pt` | **PASS** |
| 5 | Świeży clone + `git lfs pull` | **PASS** |
| 6 | Testy w czystym środowisku | **PASS** |
| 7 | Testy pomijane bez nowych wag | **PASS** |
| 8 | Dokumentacja zgodna ze stanem repozytorium | **FAIL** |
| 9 | Brak zmian poza zatwierdzonym zakresem | **PASS** (z uwagami) |

**Rekomendacja dla `27b48d9`: DO NOT MERGE** (punkt 8).
**Rekomendacja po commicie dokumentacji `d1e9163`: MERGE**, pod warunkiem akceptacji przez właściciela uwag z sekcji
„Nierozwiązane problemy” (żadna nie blokuje technicznie). Merge wykonuje wyłącznie właściciel repozytorium.

---

## 1. Wszystkie 16 commitów — PASS

- [Z] `git rev-list --count origin/main..origin/experiment/model-rebuild` = 16, `git rev-list --merges` = 0: historia
  liniowa, bez merge commitów. Merge-base = `3a1b38d` = aktualny `main`, więc PR jest aktualny względem `main`
  (GitHub: `mergeable: true`, `mergeable_state: clean`).
- [Z] Wszyscy autorzy: `freeknowledge2 <224594689+freeknowledge2@users.noreply.github.com>` (adres noreply, bez prywatnego e-maila).
- [Z] W żadnym commicie nie ma usunięć ani zmian nazw (`--diff-filter=DR` puste). Zbiór ścieżek dotkniętych przez
  dowolny commit = zbiór ścieżek w końcowym diffie, więc żaden commit nie dodał pliku, który potem zniknął z drzewa.
- [Z] Treść każdego commita zgadza się z opisem:

| Commit | Opis | Co faktycznie zmienia |
|---|---|---|
| `0a0bb43` | Phase 0–1: baseline, split, pipeline | 38 plików: `datasets/`, `models/`, `training/`, `evaluation/`, `configs/`, `kaggle/job.py`, `tests/test_pipeline.py`, `reports/` (audyt v0, manifest fazy 0), `checkpoints/baseline_original.pt` (wskaźnik LFS) |
| `bbb28e3`, `996e3e5` | kaggle/job.py | tylko `kaggle/job.py` |
| `3d5e62b` | datasets.quality: download | 1 linia w `datasets/quality.py` |
| `5a90148` | Phase 4 benchmark | 4 pliki w `experiments/hw_benchmark/out/` |
| `b3a8b18`, `eb3537a`, `36cd429`, `79e62a3`, `01ad852` | wyniki A–F | `experiments/<run>/`, `EXPERIMENTS.md`; poprawki `training/train.py` i testy w `eb3537a`, `36cd429` |
| `783a078`, `24fa016` | poprawki train.py | tylko `training/train.py` (+2 i +4/−2 linie) |
| `b1c459b` | Exp. G + zamrożenie | `reports/frozen/…json`, `experiments/G_*`, drobne flagi `--out` w `final_test.py` i `--dataset` w `job.py` |
| `38e13eb` | Phase 7–8 | wyniki testu, `release/` (bez wag), `tests/test_release.py`, `requirements-release.txt`, wpis w `.gitignore` |
| `bc26a1f` | audyt release | tylko `reports/FINAL_RELEASE_AUDIT.md` |
| `27b48d9` | poprawki docs | tylko 4 pliki `.md` |

- [Z] Kolejność zamrożenia i testu jest spójna: manifest zamrożony w `b1c459b` (02:35:28 UTC), wpisy w
  `reports/test_access_log.jsonl`: `started` 02:45:14, `completed` 02:55:42, `reports/final_test_commit.txt` = `b1c459b`,
  wyniki zacommitowane w `38e13eb` (02:59:16). `git diff b1c459b 38e13eb -- evaluation datasets models training` jest pusty,
  więc kod oceny po teście nie był zmieniany. Manifest (`reports/frozen/`) od `b1c459b` się nie zmienił.
- [W] Nie da się zweryfikować z repozytorium twierdzenia, że nieudany run Kaggle v1 (02:38) nie czytał danych testowych;
  opiera się ono na logu wykonania, którego nie ma w repo.

## 2. 239 zmienionych plików — PASS (z uwagami)

- [Z] 237 dodanych, 2 zmodyfikowane (`README.md`: +29 linii sekcji o v1; `.gitignore`: +6 reguł ignorowania wag).
  Oryginalny kod i wagi (`gui_classifier.py`, `predict_simple.py`, `test_gui.py`, `best_model_STL10.pt`, `docs/`) nie
  zostały zmienione.
- [Z] Podział: `experiments/` 177 (31 runów × 5 plików + 2 pomiary prędkości × 4 pliki + 10 plików commit/wersje + 4 pliki
  benchmark), `release/` 13, `reports/` 10, `configs/` 7, `datasets/` 7, `evaluation/` 7, `training/` 6, `models/` 3,
  `tests/` 2, po 1: `kaggle/job.py`, `checkpoints/baseline_original.pt`, `EXPERIMENTS.md`, `requirements-*.txt` (2), `README.md`, `.gitignore`.
- [W] Każda grupa ma uzasadnienie w protokole (`EXPERIMENTS.md`): kod pipeline'u, artefakty runów potrzebne do
  odtworzenia decyzji, raporty, pakiet release bez wag.
- Uwagi:
  - `experiments/hw_benchmark/out/pip_freeze.txt` (935 linii, 18 KB) to zrzut całego obrazu Kaggle. Nieszkodliwy, ale głównie szum.
  - `reports/MODEL_AUDIT_REPORT.md` i `reports/FINAL_RELEASE_AUDIT.md` są po polsku, reszta repo po angielsku.
  - `reports/MODEL_AUDIT_REPORT.md` odwołuje się do `scripts/` i `results/`, których nie ma w repo (zob. punkt 8).

## 3. Sekrety, tokeny, prywatne dane, duże pliki — PASS (z uwagami)

- [Z] `detect-secrets 1.5.0` (`scan --all-files`, cały checkout bez `*.pt`): 41 plików, wyłącznie typ
  „Hex High Entropy String”. Wszystkie trafienia ręcznie sprawdzone: to hashe SHA-256 danych STL-10, checkpointów i
  wag (`data_sha256.json`, `datasets/stl10.py`, manifesty, `model_config.yaml`). Brak sekretów.
- [Z] Regex po pełnym patchu wszystkich 16 commitów (`git log -p`, 24 240 linii) na: tokeny Kaggle (`KGAT_`,
  `kaggle.json`, `access_token`), GitHub (`ghp_`, `github_pat_`), AWS (`AKIA…`), HF (`hf_`), OpenAI (`sk-`), Slack,
  klucze prywatne, `password`, `secret`, `token=`. Jedyne trafienia: nazwy pakietów w `pip_freeze.txt`
  (`SecretStorage`, `tiktoken`) i docstring `kaggle/job.py`, który mówi, że token leży w `~/.kaggle/access_token` i nie
  trafia do kernela. Brak wartości tokenu.
- [Z] Adresy e-mail w zmianach: tylko adres noreply GitHub w metadanych commitów. Brak ścieżek domowych (`/home/…`,
  `/Users/…`, `C:\…`) i adresów IP.
- [Z] Duże pliki: jedyny blob > 500 KB wprowadzony w dowolnym z 16 commitów to `release/convnext_t160_v1/ood_stats.npz`
  (2 103 248 B). Zawiera tylko `mu` (10×768) i `P` (768×768) float32: średnie klas i macierz precyzji cech, bez obrazów.
  Nie ma żadnych wag `.pt` poza wskaźnikiem LFS. Wagi v1 (`best_model.pt`) nie występują w żadnym commicie.
- Uwagi (niskie ryzyko):
  - `kaggle/job.py` ma domyślną wartość `--user` równą nazwie konta Kaggle właściciela, a `reports/FINAL_RELEASE_AUDIT.md`
    §10 podaje nazwę prywatnego datasetu Kaggle. To identyfikatory, nie dane uwierzytelniające. Dataset pozostaje
    prywatny. Do decyzji właściciela, czy je zostawić.
  - `reports/FINAL_RELEASE_AUDIT.md` wymienia ścieżki z prywatnego magazynu roboczego (`/mnt/project-files/…`). Nie są to dane wrażliwe.
  - Token Kaggle, który wcześniej trafił do rozmowy, nie występuje w repo, ale nadal powinien zostać zrotowany.

## 4. Git LFS dla `checkpoints/baseline_original.pt` — PASS

- [Z] W drzewie Git plik jest wskaźnikiem LFS (`version https://git-lfs.github.com/spec/v1`,
  `oid sha256:f49f430482d09bf778a3bac05e8bc5106ab8e145213abd860add4b08aa76db21`, `size 296798132`).
- [Z] Wskaźnik jest identyczny jak dla `best_model_STL10.pt` na `main`: ten sam obiekt LFS, więc PR nie zajmuje
  dodatkowego miejsca w LFS.
- [Z] `git check-attr`: `filter: lfs`, `diff: lfs`, `merge: lfs`, `text: unset` (z reguły `*.pt` w `.gitattributes`).
  `.gitignore` ignoruje `checkpoints/*.pt` z wyjątkiem `!checkpoints/baseline_original.pt`. Reguły są spójne.
- [Z] `git lfs fsck`: `Git LFS fsck OK`. `git lfs ls-files -l` pokazuje oba pliki z tym samym OID jako pełne obiekty (`*`).

## 5. Świeży clone i `git lfs pull` — PASS

- [Z] `GIT_LFS_SKIP_SMUDGE=1 git clone -b experiment/model-rebuild …` do pustego katalogu, HEAD = `27b48d9`, następnie
  `git lfs pull`: 18,6 s, bez błędów.
- [Z] Po pobraniu: oba pliki mają 296 798 132 B i SHA-256 `f49f4304…aa76db21`, zgodnie ze wskaźnikiem i z
  `reports/phase0_baseline_manifest.json`. `git status` czysty.
- [Z] Plik jest poprawnym checkpointem: `torch.load` daje słownik z kluczami `epoch, model, optimizer, test_acc,
  train_acc, history`, `SmartModel().load_state_dict(...)` → „All keys matched successfully”, forward daje (1, 10).
  `python predict_simple.py <obraz>` działa na pobranych wagach.

## 6. Testy w czystym środowisku — PASS

- [Z] Nowy venv (Python 3.13.18), tylko `pip install -r requirements-release.txt` (torch 2.15.0, torchvision 0.29.2,
  numpy 2.5.5, pillow 13.0.0, scikit-learn 1.10.0, scipy 1.18.1, PyYAML 6.0.4, pytest 9.2.0). Uruchomienie z
  `env -i`, nowym pustym `HOME` (bez cache torch/pip), `-p no:cacheprovider`:
  `pytest -q -rs tests` → **15 passed, 3 skipped, 1 warning** w 12 s. Po testach `git status` czysty.
- [Z] Ostrzeżenie: `evaluation/calibration.py:41` konwertuje tensor z `requires_grad=True` na skalar. Kosmetyczne.
- [W] Repozytorium nie ma CI (brak `.github/workflows`, 0 check runs dla `27b48d9`), więc testy nie uruchamiają się
  automatycznie przy PR.

## 7. Testy pomijane bez nowych wag — PASS

- [Z] Pominięcia są jawne i warunkowe (`pytest.mark.skipif` na zmiennych środowiskowych), z czytelnym powodem:

| Test | Warunek | Powód w raporcie pytest |
|---|---|---|
| `test_pipeline.py::test_data_hashes` | brak `STL10_DIR` | `set STL10_DIR to run data-integrity tests` |
| `test_release.py::test_predictor_outputs` | brak `RELEASE_WEIGHTS` | `RELEASE_WEIGHTS not set` |
| `test_release.py::test_predictor_on_val_images` | brak `RELEASE_WEIGHTS` lub `STL10_DIR` | `needs RELEASE_WEIGHTS and STL10_DIR` |

- [Z] Żeby sprawdzić, że pominięcia nie ukrywają błędów, uruchomiłem je lokalnie (bez publikowania czegokolwiek):
  - Wagi v1 z prywatnego magazynu: SHA-256 `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe` =
    `weights_sha256` w `model_config.yaml`.
  - STL-10 pobrane z oficjalnego źródła (2,64 GB), SHA-256 czterech plików zgodne z `datasets/stl10.py`.
  - `STL10_DIR=… RELEASE_WEIGHTS=… pytest -q tests` → **18 passed**, 0 skipped.
  - `python -m release.reproduce_eval` (bez `--test`, CPU): val accuracy 0.994, pokrycie abstencji 0.95, zgodnie z
    `release_check.json`.
  - `python -m evaluation.reproduce_baseline` (oryginalny model, dozwolone przez protokół): 0.919625; zapisany
    `reports/baseline_original_test.json` jest bajtowo identyczny z wersją w repo.
  - Nowy model nie był uruchamiany na zbiorze testowym (zasada one-shot).
- Uwagi: `test_data_hashes` sprawdza tylko `train_X.bin`, a `test_predictor_outputs` sprawdza schemat wyniku i
  determinizm na losowych obrazach, nie poprawność klasyfikacji. Słabe, ale uczciwie opisane testy.
  `Predictor` nie weryfikuje SHA-256 ładowanych wag.

## 8. Dokumentacja zgodna ze stanem repozytorium — FAIL

Nowe dokumenty v1 są poprawne:
- [Z] Liczby w `release/convnext_t160_v1/evaluation_report.md`, `model_card.md` i w nowej sekcji README zgadzają się z
  `reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json` (98.875%, CI [98.625, 99.0875], 91.9625%, ECE 0.0050,
  korupcje 0.9441 / 0.6812, CIFAR-10 0.9121 / 0.3317, Caltech 0.966 / 0.8226, Imagewoof 0.9572 / 0.6393, AUROC
  Mahalanobis 0.9991) oraz z `model_config.yaml` (T = 0.5669, próg −3689.76, hash wag).
- [Z] Instrukcja „15 passed, 3 skipped” i opis uruchamiania testów z README są prawdziwe (punkt 6).

Natomiast dokumentacja jako całość po merge'u nie odpowiada repozytorium:
- [Z] README (część z `main`, pozostawiona w PR) każe uruchamiać `quick_predict.py`, `use_model.py`, `colab_training.py`
  i pokazuje `training_results.png`: żaden z tych plików nie istnieje. Tabela „Performance by Class” jest niezgodna z
  pomiarem (np. dog recall 0.89 w README vs 0.841 zmierzone). Tabela „Literature Average 80–85%, ResNet50 78.3%”
  nie ma źródła; „state-of-the-art” jest nieuzasadnione.
- [Z] `docs/BENCHMARKS.md` podaje CIFAR-10 87.3%; zmierzone 33.2% (v0). `docs/API.md` i `docs/TRAINING.md` odwołują
  się do nieistniejących `quick_predict.py`, `use_model.py`, `colab_training.py`, `download.py`.
- [Z] `PROJECT_STRUCTURE.md` i `PROJECT_STATUS.md` opisują pliki, których nie ma (`STL10_CHECKLIST.md`,
  `INSTRUKCJA_COLAB.md`, `pyrightconfig.json`, …), mówią, że `checkpoints/` jest ignorowany w całości, i pomijają nowy pipeline.
- [Z] `reports/MODEL_AUDIT_REPORT.md` odwołuje się do `scripts/*.py` i `results/`, których nie ma w repo.
- [Z] `EXPERIMENTS.md`: zasada 4 wymienia `versions.txt` i `pip_freeze.txt` w każdym katalogu runu (nie ma ich tam), a
  pusta linia rozcina tabelę rejestru (wiersze od `E_fixmatch_convnext` renderują się poza tabelą).

[W] Większość tych błędów pochodzi z `main`, ale PR deklaruje „correct release documentation”, a po merge'u README
przedstawiałoby dwie sprzeczne wersje stanu projektu. Dlatego FAIL.

## 9. Zmiany w zatwierdzonym zakresie — PASS (z uwagami)

- [Z] Zakres PR = plan przebudowy opisany w `EXPERIMENTS.md` (fazy 0–8): zachowanie baseline'u, zamrożony split,
  pipeline, eksperymenty A–G na walidacji, zamrożenie, jednorazowy test, pakiet release bez wag, audyt. Wszystkie
  pliki mieszczą się w tych kategoriach. Oryginalne pliki aplikacji i wagi nie są zmienione.
- [Z] Zgodnie z ustaleniami: wag v1 nie ma w repo, kanał dystrybucji nieustalony, status licencji wag „requires legal
  review” jest opisany w model card. Zbiór testowy otwarty raz dla nowego modelu.
- Uwagi do potwierdzenia przez właściciela:
  - `kaggle/job.py` to narzędzie infrastrukturalne z domyślną nazwą konta (punkt 3).
  - `reports/MODEL_AUDIT_REPORT.md` (audyt z 2026-12-14) wcześniej był trzymany poza repo; jego włączenie należy uznać
    za objęte zatwierdzeniem PR.

## Nierozwiązane problemy

| # | Problem | Waga | Status po `d1e9163` |
|---|---|---|---|
| 1 | Nieaktualna / nieprawdziwa dokumentacja (punkt 8) | wysoka | **rozwiązane** w `d1e9163` (zob. niżej) |
| 2 | Brak CI uruchamiającego `pytest` dla PR | średnia | otwarte (wymaga zmiany poza dokumentacją) |
| 3 | Dystrybucja wag v1 nieustalona; status prawny wag wymaga przeglądu | średnia | otwarte, decyzja właściciela |
| 4 | Domyślne `--user` w `kaggle/job.py` i nazwa prywatnego datasetu w `FINAL_RELEASE_AUDIT.md` §10 | niska | otwarte, decyzja właściciela (docs radzą podawać `--user` jawnie) |
| 5 | Rotacja wcześniej ujawnionego tokenu Kaggle | średnia (poza repo) | otwarte, akcja właściciela |
| 6 | „Zapieczętowanie” testu to konwencja w kodzie (`allow_test=True`), nie kontrola dostępu | niska | opisane w `docs/TRAINING.md` |
| 7 | `Predictor` nie sprawdza hasha wag; słabe asercje części testów | niska | opisane w `docs/API.md`; kod bez zmian |
| 8 | `reports/MODEL_AUDIT_REPORT.md` odwołuje się do skryptów spoza repo | niska | opisane w `reports/README.md` |
| 9 | Ostrzeżenie `requires_grad` w `evaluation/calibration.py:41` | kosmetyczna | otwarte |
| 10 | `requirements.txt` (z `main`) zawiera pakiet `tk`, który nie instaluje Tkintera | niska | otwarte |

## Ponowna kontrola po commicie dokumentacji

Commit `d1e9163f929e3b5a790e50e4538c4ac806d68d9f` („Docs: professional GitHub documentation …”), rodzic `27b48d9`:

- [Z] Zmienia wyłącznie pliki `.md`: 9 zmodyfikowanych (`README.md`, `CONTRIBUTING.md`, `EXPERIMENTS.md`,
  `GIT_SETUP.md`, `PROJECT_STATUS.md`, `PROJECT_STRUCTURE.md`, `docs/API.md`, `docs/BENCHMARKS.md`, `docs/TRAINING.md`)
  i 6 nowych (`CHANGELOG.md`, `SECURITY.md`, `reports/README.md`, `.github/pull_request_template.md`,
  `.github/ISSUE_TEMPLATE/bug_report.md`, `.github/ISSUE_TEMPLATE/feature_request.md`). Żaden plik `.py`, `.yaml`,
  `.json`, `.npz`, `.pt` ani wskaźnik LFS nie jest dotknięty.
- [Z] Brak sekretów, e-maili i nazw kont w diffie (ten sam regex co w punkcie 3).
- [Z] `pytest -q tests` na `d1e9163` w tym samym czystym venv: 15 passed, 3 skipped.
- [Z] Wszystkie względne linki w zmienionych plikach `.md` wskazują istniejące pliki, poza celowo nieobecnym
  `release/convnext_t160_v1/best_model.pt` (opisanym jako niedystrybuowany).
- [Z] Liczby w nowym README i `docs/BENCHMARKS.md` pochodzą z `reports/final_test_…json`,
  `reports/baseline_original_test.json`, `evaluation_report.md` i `EXPERIMENTS.md`; usunięto twierdzenia bez pokrycia
  i odwołania do nieistniejących plików. Przykład kodu v0 z `docs/API.md` i `predict_simple.py` z README uruchomione na wagach z LFS.
- [W] Punkt 8 po tym commicie: **PASS**. Pozostałe punkty bez zmian (commit nie dotyka kodu ani danych).

**Końcowa rekomendacja: MERGE** gałęzi w stanie zawierającym `d1e9163` i ten raport, po akceptacji przez właściciela
otwartych punktów 2–5. Ten audyt niczego nie scala.

## Końcowa kontrola przed merge (2026-12-15, po zatwierdzeniu kierunku MERGE przez właściciela)

Stan sprawdzony: gałąź na `f17ed71`, świeży clone + `git lfs pull`. Ten raport jest następnym commitem i zmienia tylko ten plik.

| # | Kontrola | Wynik |
|---|---|---|
| 1 | `d1e9163` i `28661aa` są w PR | **PASS**: lista commitów PR z API GitHub = 16 pierwotnych + `d1e9163`, `28661aa`, `f17ed71` |
| 2 | Dokumentacja bez nieistniejących ścieżek i niepotwierdzonych wyników | **PASS**: wszystkie względne linki we wszystkich `.md` działają. Ścieżki w backtickach, których nie ma w repo, to: wagi v1 i pliki runów (`best_model.pt`, `best.pt`, `last.pt`) opisane jako niedystrybuowane lub generowane, `kaggle.json` w zakazach commitowania, usunięte pliki wymienione w `CHANGELOG.md` oraz odwołania historyczne w raportach audytów (wyjaśnione w `reports/README.md`). Dawne twierdzenia (CIFAR-10 87.3%, „Literature Average”, „state-of-the-art”, 99.08%, 2.5 h) nie występują w dokumentacji użytkowej. Jedyne „87.3%” to zmierzona dokładność v0 przy korupcjach oświetlenia. |
| 3 | Domyślna nazwa konta Kaggle usunięta z `kaggle/job.py` | **PASS** (`f17ed71`): `--user` bierze wartość z `KAGGLE_USERNAME`, a bez niej skrypt kończy się błędem użycia (exit 2). Sprawdzone `--dry`: bez obu → błąd, `KAGGLE_USERNAME=envuser` → `envuser/or-t`, `--user cliuser` → `cliuser/or-t`. Nazwa nadal występuje w starszej historii Git (bez przepisywania historii) i w nagłówku §10 `reports/FINAL_RELEASE_AUDIT.md`. |
| 4 | Wagi v1 i dataset Kaggle nieopublikowane | **PASS**: żaden commit nie zawiera `best_model.pt`; po `27b48d9` nie ma blobów > 100 KB; nie wykonywano żadnych operacji na Kaggle |
| 5 | Brak zmian wag, checkpointów, konfiguracji treningu, wyników eksperymentów | **PASS**: `git diff 27b48d9..f17ed71` dotyka tylko 16 plików `.md` i `kaggle/job.py`; zero zmian w `*.pt`, `*.yaml`, `*.json`, `*.jsonl`, `*.csv`, `*.npz`, `configs/`, `experiments/`, `checkpoints/`, `release/convnext_t160_v1/`. LFS: `fsck OK`, oba pliki `f49f4304…` |
| 6 | Status testów | **PASS**: czysty venv: 15 passed, 3 skipped; z `STL10_DIR` i `RELEASE_WEIGHTS`: 18 passed |
| 7 | Brak niezamierzonych zmian w PR | **PASS**: PR względem `main`: 253 pliki (244 A, 9 M, 0 D); względem audytowanego `27b48d9` doszło 17 plików z punktu 5, wszystkie zamierzone. `main` nadal `3a1b38d` |

**Status: PR #1 jest gotowy do MERGE.** Merge wymaga osobnej zgody właściciela.

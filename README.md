# SymbolOnLine

Настольное приложение для распознавания одиночных рукописных символов. Поддерживает **латиницу** (78 классов) и **кириллицу** (92 класса), включая цифры `0–9` и 16 знаков ASCII `. , ; : ? ! ' " ( ) % - @ $ < >`.

Распознавание работает локально на CPU через NumPy (предобученные веса `models/*.npz` включены в поставку).

## Запуск (Windows)

Требуется **Python 3.12+**. Интерфейс, сборщик почерка и превью работают на `PySide6`, инференс — на `NumPy`. `PyTorch` нужен только для переобучения моделей.

Если `venv` ещё нет, создайте его командой `python -m venv venv` из корня проекта с Python 3.12 или новее. Затем выполните в PowerShell

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
```

В PyCharm выберите интерпретатор `venv\Scripts\python.exe` и запустите `main.py`.

## Использование

1. Выберите алфавит (**Латиница** / **Кириллица**), группу символов и модель (по умолчанию — **Гибридная**; доступны также **По изображению** и **По траектории**).
2. Нарисуйте символ мышью и нажмите **«Распознать»**.
   - В группах «Все символы» и «Знаки» одиночный клик распознаётся как точка в любом месте холста. Для запятой нарисуйте короткий штрих с хвостиком, для двоеточия поставьте две точки.
   - После распознавания можно переключать модель, группу или разлиновку — ответ пересчитается на тех же штрихах.
3. Справа отображаются итоговый ответ и варианты с вероятностью выше 1 %. Начните рисовать новый символ, чтобы очистить холст автоматически, или нажмите «Очистить».

**Режимы ввода**

- **Свободный ввод (по умолчанию).** В группах «Все символы» и «Буквы» окно объединяет восемь латинских пар регистра (`Z/z`, `S/s`, `C/c`, `O/o`, `V/v`, `W/w`, `X/x`, `K/k`) или 22 кириллические пары. В группах одного регистра («A–Z» и «a–z», «А–Я» и «а–я») каждый ответ содержит одну букву.
- **Разлиновка.** Флажок отображает верхнюю и базовую линии. Строчные буквы пишутся между линиями, прописные начинаются выше верхней. Окно показывает одиночный ответ с выбранным регистром.

## Качество текущих моделей

Результаты в группе «Все символы» приведены в формате **точный класс / показанный ответ**. Показанный ответ считается верным, если исходная метка входит в него, в том числе как одна из букв пары. С разлиновкой окно показывает один символ.

| Набор | Линии | CNN (изображение) | GRU (траектория) | Гибрид |
| --- | --- | ---: | ---: | ---: |
| Латиница, UJI + Pendigits (5 000) | Выкл. | 85,24% / 89,10% | 80,90% / 84,44% | **87,46% / 91,44%** |
| Латиница, UJI + Pendigits (5 000) | Вкл. | 86,88% | 83,12% | **89,68%** |
| Кириллица, размещённые по строке (6 402) | Выкл. | 87,88% / 89,61% | 84,66% / 87,02% | **89,96% / 91,85%** |
| Кириллица, размещённые по строке (6 402) | Вкл. | 90,08% | 87,16% | **92,42%** |
| Кириллица, полный свободный тест (6 771) | Выкл. | 87,31% / 89,56% | 85,23% / 87,70% | **89,60% / 91,97%** |
| Кириллица, ввод мышью (132) | Выкл. | 75,76% / 92,42% | 75,00% / 92,42% | **80,30% / 96,21%** |

> Основные тесты используют планшетные записи UJI и Pendigits, а кириллический тест дополнительно включает синтетику и Russian Handwritings Tracked. Для Pendigits разлиновка смоделирована. Строка «ввод мышью» относится к отдельной пользовательской выборке из 132 записей.

## Как устроено распознавание

- **CNN (`models/*symbols.npz`)** растеризует штрихи в 32×32. Минимальный размер рамки в 60 логических пикселей сохраняет масштаб коротких знаков. В группе «Цифры» рисунок масштабируется на весь растр. В группе «Все символы» CNN пересчитывает оценки цифр только при свободном вводе.
- **GRU (`models/*trajectory.npz`)** обрабатывает упорядоченные штрихи одним слоем и использует 64 скрытых признака. Шаг пересэмплирования в нормализованных координатах равен `1/32` для латиницы и `1/16` для кириллицы.
- **Гибрид** объединяет вероятности CNN (`p`) и GRU (`q`) по формуле `p^(1 − w) × q^w` и нормирует результат. В поставляемых моделях вес GRU равен 0,5 без линий и 0,4 с линиями. Если CNN выбрала цифру, защита мелких цифр использует только CNN при ненулевом размахе до 30 логических пикселей и плавно возвращает вес GRU между 30 и 60. Защита действует без линий в группах «Все символы» и «Цифры» обоих алфавитов.
- **Разлиновка (`models/*guides.npz` и ветвь в GRU)** добавляет геометрические поправки по высоте и положению символа относительно линий холста (120 и 203,2 логического пикселя от верхнего края). В группе «Цифры» CNN и GRU используют только форму штрихов.

## Тесты, сбор почерка и обучение

### Автотесты

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Сбор своего почерка (кириллица)

```powershell
.\venv\Scripts\python.exe training/collect_cyrillic.py
```

Записи сохраняются в `data/cyrillic_custom/` (формат JSONL, поддерживаются свободный ввод и запись с разлиновкой). Горячие клавиши: `Space` / `Enter` — сохранить, `Esc` / `Backspace` — очистить.

### Воспроизведение обучения и бенчмарков

Для обучения установите CPU-версию PyTorch. Для чтения архива Pendigits нужен `gzip` в `PATH`. На Windows подходит `gzip.exe` из Git for Windows.

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

По умолчанию скрипты обучения сохраняют новые веса в `artifacts/candidates/`. Для публикации укажите `--output` с путём к архиву в `models/`. У `training.train_guides cyrillic` этот аргумент задаёт каталог для двух архивов.

Загрузите исходные архивы UJI и Pendigits (UNIPEN) для обоих алфавитов.

```powershell
$uji = Join-Path $env:TEMP 'uji-pen-characters-v2.zip'
$pendigits = Join-Path $env:TEMP 'symbol-pendigits.zip'
curl.exe -fLsS 'https://archive.ics.uci.edu/static/public/177/uji%2Bpen%2Bcharacters%2Bversion%2B2.zip' -o $uji
curl.exe -fLsS 'https://archive.ics.uci.edu/static/public/81/pen%2Bbased%2Brecognition%2Bof%2Bhandwritten%2Bdigits.zip' -o $pendigits
```

**Латиница**

```powershell
.\venv\Scripts\python.exe -m training.train_latin symbols $pendigits $uji
.\venv\Scripts\python.exe -m training.train_guides latin $uji --symbols-model artifacts/candidates/symbols.npz
.\venv\Scripts\python.exe -m training.train_latin trajectory $pendigits $uji
.\venv\Scripts\python.exe -m training.benchmark_handwriting --uji $uji --pendigits $pendigits
```

Команда бенчмарка оценивает поставляемые модели. Чтобы проверить кандидатов, передайте пути к ним через `--symbols-model`, `--trajectory-model` и `--guide-model`.

Подкоманда `training.benchmark_handwriting evaluate` оценивает отдельный корпус и поддерживает сравнение с историческим классификатором. Подкоманда `training.benchmark_handwriting tune` подбирает веса гибрида на валидационной выборке. Список аргументов доступен через `--help` после имени подкоманды.

**Кириллица**

```powershell
.\venv\Scripts\python.exe training/cyrillic_data.py --uji $uji --pendigits $pendigits
.\venv\Scripts\python.exe -m training.train_cyrillic symbols --epochs 36
.\venv\Scripts\python.exe -m training.train_cyrillic trajectory --epochs 48
.\venv\Scripts\python.exe -m training.train_guides cyrillic --models artifacts/candidates
.\venv\Scripts\python.exe -m training.benchmark_cyrillic
```

Для состава полного теста из таблицы добавьте при сборке датасета `--tracked $tracked`, где `$tracked` — путь к ZIP всего репозитория Russian Handwritings Tracked. Результаты теста мышью зависят от записей в `data/cyrillic_custom/`. Кириллический бенчмарк оценивает модели из `models/`.

Для визуальной проверки кириллического датасета используйте `.\venv\Scripts\python.exe training/preview_cyrillic.py --uji $uji --pendigits $pendigits`.

## Источники данных и лицензии

- UJI Pen Characters v2 — F. Prat, M. Castro, D. Llorens, A. Marzal, J. Vilar, 2008. [Датасет UCI](https://doi.org/10.24432/C5FG8S) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Pen-Based Recognition of Handwritten Digits (Pendigits) — E. Alpaydin, F. Alimoglu, 1996. [Датасет UCI](https://doi.org/10.24432/C5MG6K) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Russian Handwritings Tracked — D. Yatsenko, K. Smirnov, 2022. [Датасет Mendeley, CC BY 4.0](https://doi.org/10.17632/3h6h5d7xg2.1) · [Исходный репозиторий, GPL-3.0](https://github.com/Skvayzer/russian_handwritings_tracked)

# Решение: ранжирование объявлений в поиске

Проект содержит воспроизводимый код обучения модели LightGBM, формирования `submission.csv` и упаковки ответа в формат `submission-top10.txt`.

## Состав проекта

- `train_predict.py` — загрузка данных, построение признаков, обучение модели и получение прогнозов.
- `pack_submission.py` — штатный скрипт упаковки прогнозов в компактный формат для отправки.
- `requirements.txt` — зависимости Python.

## Данные

Распакуйте архив с данными. В рабочей папке должны находиться:

```text
train.csv.gz
test.csv.gz
sample_submission.csv
```

Скрипты запускаются из этой папки либо с явным указанием путей к файлам.

## Установка

Рекомендуется Python 3.10 или новее.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Обучение и получение прогнозов

Из папки с данными и скриптами выполните:

```bash
python train_predict.py --train train.csv.gz --test test.csv.gz --sample sample_submission.csv --output submission.csv
```

По умолчанию используется LightGBM с регрессионной целью по значениям `target` (0, 1, 3). В признаки входят исходные числовые характеристики, коды категории и локации, простые признаки текста запроса/заголовка, логарифмические преобразования и относительные характеристики объявления внутри `search_id`.

Для изменения числа итераций можно передать `--iterations 1200`. Полный список аргументов доступен через `python train_predict.py --help`.

## Упаковка для платформы

После создания `submission.csv` выполните:

```bash
python pack_submission.py submission.csv --candidates test.csv.gz --output submission-top10.txt
```

## Проверки

`pack_submission.py` проверяет, что в прогнозе ровно три колонки (`search_id`, `item_id`, `score`), пары не повторяются, число пар совпадает с тестом и каждый скор является конечным числом. При ранжировании используется заданное организаторами правило сортировки, включая лексикографическое разрешение равных скоров по `item_id`.



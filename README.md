# HSE MM HW2 - Оценка Мультимодальных Моделей

Проект для оценки мультимодальных языковых моделей (GPT-4o, Claude-3-Opus, GigaChat, QWEN, Inter-VL) на различных задачах с товарами Amazon:

- Классификация товаров по категориям
- Генерация названий товаров
- Генерация описаний товаров

## Структура репозитория

```
├── llms_eval/  #  моя попытка завести созданные бенчмарки в LLMS-Eval
│               #  к сожалению, модели оттуда не запускаются на mps и для регистрации новых моделей надо форкать и переписывать либу
│   ├── custom_llms_eval_modules/ 
│       ├── __pycache__/
│       ├── __init__.py
│       ├── amazon_classification.yaml  # регистрация классификации-задачи
│       ├── amazon_utils.py
│       └── evaluate_classification.py # инференс на Qwen
│   
├── benchmarks_creation.ipynb # тетрадка где подробно описывается создание бенчмарков
├── colab_vllm_evaluation.ipynb # инференс Qwen'а
├── evaluation.py # скрипт оценки
├── metrics_utlis.py # скрипт подсчета всех метрик
├── model_api_utils.py # вызовы моделей
├── README.md
└── requirements.txt
```

## Результаты прогонов и анализ результатов


### Классификация

| Модель                 | Acc@1           | Acc@3 | MRR   | F1 (macro)      |
|------------------------|-----------------|-------|-------|-----------------|
| ChatGpt4o              | 0.73[0.70-0.76] | 0.90  | 0.8   | 0.53[0.51-0.56] |
| GigaChat-2-Pro         | 0.65[0.62-0.68] | 0.78  | 0.70  | 0.45[0.42-0.48] |
| Qwen2-VL-2B-Instruct   | 0.22[0.19-0.25] | 0.35  | 0.28  | 0.17[0.13-0.20] |

- ChatGPT-4o показывает лучшие результаты по всем метрикам
- Основная проблема Qwen и GigaChat - неследование формату

GigaChat - выбирает категории не из списка

```
"true_label": "All Beauty",
            "predicted_labels": [
                "Toys & Games",
                "unknown",
                "unknown"
            ],
            "raw_response": "<answer1>Toys & Games</answer1>\n<answer2>Costume Accessories</answer2>\n<answer3>Costume Wigs</answer3>",
```

Qwen - отдает лейблы не в формате `<answerN> </answerN>`

```
"true_label": "Camera & Photo",
            "predicted_labels": [
                "unknown",
                "unknown",
                "unknown"
            ],
            "raw_response": "Answer1: Amazon Home\nAnswer2: Toys & Games\nAnswer3: Entertainment",

"true_label": "AMAZON FASHION",
            "predicted_labels": [
                "unknown",
                "unknown",
                "unknown"
            ],
            "raw_response": "Amazon Fashion\nAll Beauty\nAmazon Devices",
```

### Генерация описания

| Модель               | BLEU  | ROUGE-1 | ROUGE-2 | ROUGE-L | CLIP score | LLM-as-a-judge score |
|----------------------|-------|---------|---------|---------|------------|----------------------|
| ChatGpt4o            | 0.007 | 0.22    | 0.02    | 0.12    |  0.74      |   2.57               |
| GigaChat-2-Pro       | 0.01  | 0.21    | 0.03    | 0.12    |  0.71      |   2.77               |
| Qwen2-VL-2B-Instruct | 0.007 |  0.19   | 0.03    | 0.11    |  0.73      |   2.5                | 


- Все модели показывают крайне низкие результаты на статических метриказ. Это означает, что сгенерированные тексты почти дословно не совпадают с эталонными.
- Модели показывают довольно схожие результаты по CLIP-score
- GigaChat показывает самый высокий скор по LLM-as-a-judge, возможно, что это из-за преубежденности модели на саму себя


### Генерация названия

| Модель               | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | CLIP score | LLM-as-a-judge score |
|----------------------|------|---------|---------|---------|------------|----------------------|
| ChatGpt4o            | 0.05 |  0.43   |  0.19   |  0.35   | 0.77       |  2.95                |
| GigaChat-2-Pro       | 0.06 |  0.39   |  0.19   |  0.34   | 0.74       |  2.93                |
| Qwen2-VL-2B-Instruct | 0.04 |  0.37   |  0.18   |  0.32   | 0.71       |  2.81                |

- Здесь все показатели намного выше, чем у описаний, что логично (названия короче и более предсказуемы). ChatGPT-4o лидирует по ROUGE-1/L, а GigaChat — по BLEU. Разница минимальна, можно считать их результаты очень близкими.
- Здесь ChatGPT и GigaChat-2-Pro показывают практически идентичные, очень высокие результаты. Это значит, что обе модели генерируют названия отличного качества, которые трудно различить "вслепую". Или что ChatGPT генерирует действительно хорошие описания, а GigaChat возможно предубежден на свои ответы
- Как кажется, по генерации описания и названия можно сделать вывод, что для генеративных задач лучше всего оценка через людей - SbS или pointwise
- Проблема в основном на метриках из-за низкого качества "эталонных" названий и описаний, их для идеального бенчмарка нужно писать людьми по критериям


## Как запустить

Перед прокачками по API нужно создать SOY и Гигачат токены и положить их в `.env`

```
GIGACHAT_CREDENTIALS=
SOY_TOKEN=
```

И после выполнить команды

```
pip install -r requirements.txt
python evaluate.py + аргументы
```

| Аргумент | Тип | По умолчанию | Описание |
|----------|-----|--------------|----------|
| `--task-name` | str | `classification` | Название задачи: `classification`, `title_generation`, `description_generation` |
| `--debug` | flag | `False` | Включает режим отладки (ограничивает количество примеров) |
| `--debug-limit` | int | `5` | Количество примеров для обработки в режиме отладки |
| `--models` | str | `gpt-4o,claude-3-opus,GigaChat` | Список моделей для оценки (через запятую), **NB!** api claude периодически ложится |
| `--use-llm-judge` | flag | `False` | Использовать LLM-as-a-Judge (GigaChat) для генеративных задач |

После некоторого времени инференса код выдаст несколько папок с результатами прогонов и выведет в консоль таблицу с метриками

### Несколько потенциально полезных примеров запуска 

Отладить, что все работает
```
python evaluate.py --debug --task-name classification
```

Посмотреть на работу LLM as a jugde

```
python evaluate.py --debug --task-name classification --models gpt-4o,GigaChat --use-llm-judge
```

Запустить полную оценку на работающих моделях (claude прилег)
```
python evaluation.py --task-name classification --models gpt-4o,GigaChat
python evaluation.py --task-name title_generation --models gpt-4o,GigaChat --use-llm-judge
python evaluation.py --task-name description_generation --models gpt-4o,GigaChat --use-llm-judge
```

python evaluation.py --task-name classification --debug --debug-limit 300 --models gpt-4o,GigaChat 

## Метрики

### Метрики для классификации:

- **acc@1**: точность по топ-1 предсказанию
- **acc@3**: точность по топ-3 предсказаниям
- **MRR (Mean Reciprocal Rank)**: средний обратный ранг
- **F1-macro**: макро-усредненная F1-мера

Для f1 и acc@1 считаются доверительные 95% интервалы методом бустрепа

### Метрики для генеративных задач:

**Автоматические метрики:**
- **BLEU**: оценка схожести n-грамм между сгенерированным и эталонным текстом
- **ROUGE-1, ROUGE-2, ROUGE-L**: оценка overlap на уровне униграмм, биграмм и длинных подпоследовательностей
- **CLIP Text Similarity**: косинусная схожесть текстовых эмбеддингов из модели CLIP

**LLM-as-a-Judge (запускается опционально):**
- **LLM Judge Score**: оценка от 1 до 5, выставленная моделью GigaChat. Модель оценивает качество сгенерированного текста по сравнению с эталоном и обосновывает оценку

## Отвлеченное рассуждение о применимости evaluation фреймворков

После довольно долгого 
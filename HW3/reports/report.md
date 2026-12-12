# HW3. Journey to Springfield: отчёт

Участники: TODO (ФИО, до 4 человек) · Kaggle-команда: TODO

Числа с пометкой TODO заполняются по результатам ваших запусков.

## Команды запуска (из каталога `hw3/`)

Данные Симпсонов скачиваются автоматически через `kagglehub` (нужен доступ к соревнованию), CIFAR-10 — через `torchvision`.
Модели и их стадии описаны в `configs/stack.yaml`; обучать можно выборочно.

```bash
python -m src.run list                                   # какие модели есть, какие стадии, есть ли веса
bash run.sh                                              # всё: final_dropout, final_nodropout, cifar_ft (предобучение -> дообучение), сравнение, стекинг
MODELS=final_dropout,cifar_ft bash run.sh                  # только эти модели
MODELS=cifar_ft STAGES=pretrain bash run.sh              # только предобучение на CIFAR-10
MODELS=cifar_ft STAGES=train RETRAIN=1 bash run.sh       # только заново дообучить на Симпсонах (предобучение сохраняется)
MODELS=final_dropout RETRAIN=1 bash run.sh                 # обучить заново модель, у которой уже есть веса (старые уйдут в архив)
MODELS=final_dropout RESUME=1 bash run.sh                  # продолжить обучение с имеющихся весов
bash run_stack.sh                                        # только стекинг на готовых весах
bash clean_old_experiments.sh                            # удалить артефакты убранных моделей (спросит подтверждение)
```

То же по шагам (`$DATA_DIR` печатает `kagglehub`):

```bash
python -m pip install -r requirements.txt kaggle kagglehub
python -m src.pretrain --config configs/pretrain_cifar10.yaml                    # предобучение на CIFAR-10 -> models/pretrain_cifar10.pt
python -m src.train    --config configs/cifar_ft.yaml --data "$DATA_DIR"         # дообучение на Симпсонах -> models/cifar_ft.pt
python -m src.evaluate --config configs/cifar_ft.yaml --data "$DATA_DIR" --weights models/cifar_ft.pt
python -m src.predict  --config configs/cifar_ft.yaml --data "$DATA_DIR" --weights models/cifar_ft.pt --output submission.csv
python -m src.stack fit     --stack-config configs/stack.yaml --data "$DATA_DIR"
python -m src.stack predict --stack-config configs/stack.yaml --data "$DATA_DIR" --output submission_stack.csv
python -m src.run compare                                                        # сводная таблица и графики
```

Итоговые веса: TODO (ссылка). Коммит: TODO.

## Валидация

Размеченные данные Симпсонов делятся стратифицированно (по каждому классу одинаковые доли, seed 13) на три непересекающиеся
части (`split_indices` в `src/data.py`):

| Часть | Доля | Для чего используется |
|:--|--:|:--|
| train | 70% | обучение базовых моделей |
| val | 15% | выбор эпохи и гиперпараметров базовых моделей, сравнение экспериментов |
| stack | 15% | только мета-модель стекинга: базовые модели её не видели ни при обучении, ни при выборе эпохи |

Метрика выбора — micro-F1 (совпадает с accuracy при одном классе на объект), дополнительно macro-F1.
Разбиение одинаково для всех моделей (одни seed и доли), `src.stack` проверяет это и падает с ошибкой при расхождении.
Предобучение на CIFAR-10 данных Симпсонов не использует, поэтому утечки в val/stack нет.

**Оценка стекинга.** Мета-модель оценивается вложенной кросс-валидацией на stack-части: во внешних фолдах считается
итоговая оценка, а гиперпараметры (C логистической регрессии, tau поправки на частоты) и способ объединения
подбираются только внутри обучающей части каждого фолда. Поэтому оценка не завышена подбором параметров.
К ней добавлены bootstrap-интервалы macro-F1 и парное сравнение с лучшей одной моделью (`reports/stack_report.json`).
Контроль на утечку: на перемешанных метках процедура даёт случайный уровень (micro-F1 около 0.04).
Если в конфигах `stack_fraction: 0`, `src.stack` работает в режиме `legacy_val` (мета-модель на val) и предупреждает,
что оценка оптимистична.

Цена протокола: модели обучаются на 70% данных вместо 85%, поэтому их отдельные метрики могут быть чуть ниже прежних.

## Модели

1. **final_dropout** — лучшая из прежних моделей (`ConvClassifier`, `type: conv_classifier`): 4 блока ConvBlock (первая свёртка
   со stride=2), BatchNorm, AdaptiveAvgPool2d(2), голова 128 -> 42, вход 96x96, аугментации, **Dropout2d 0.15** в блоках,
   AdamW lr 5e-4, weight_decay 1e-3, батч 128, 25 эпох.
2. **final_nodropout** — то же самое, **без Dropout** (`dropout: 0.0`). Единственное отличие от предыдущей — dropout, остальное идентично.
3. **cifar_ft** — перенос обучения (transfer learning): та же CNN сначала обучается на CIFAR-10, затем дообучается
   на Симпсонах.

### Перенос обучения: CIFAR-10 -> Симпсоны (`src/pretrain.py`, `configs/cifar_ft.yaml`)

*Предобучение* (`configs/pretrain_cifar10.yaml`): CIFAR-10 (датасет семинара 11), 30 000 картинок для обучения и 5 000 для
валидации (поровну по 10 классам), картинки 32x32 увеличиваются до 64x64 (вход Симпсонов), аугментации как в семинаре:
RandomCrop с reflect-паддингом, отражение, ColorJitter; те же константы нормализации. Архитектура свёрточной части
идентична моделям для Симпсонов, голова на 10 классов.

*Дообучение*: свёрточная часть копируется из предобученной модели, голова на 42 класса инициализируется заново.
Первые 2 эпохи учится только голова (backbone заморожен), далее размораживается всё; у свёрточной части скорость обучения
в 0.3 раза меньше, чем у головы (AdamW + OneCycle). Под макро-F1: веса классов `sqrt` в потере, label smoothing, выбор
эпохи по macro-F1, TTA с отражением.

## Логи обучения и повторное обучение

Для каждой модели пишется `runs/<имя>/history.json` — после каждой эпохи, поэтому лог остаётся и при прерывании обучения.
В нём: полный конфиг, `run_info` (версии, устройство, размеры train/val/stack, число параметров, оптимизатор и скорости
обучения по группам, шаги на эпоху, коммит git, предобучение/продолжение) и список эпох. У каждой эпохи: `train_loss`,
`train_accuracy`, `val_loss`, `val_accuracy`, `micro_f1`, `macro_f1`, `balanced_accuracy`, `lr` и `lr_groups`, `backbone_frozen`,
`grad_norm_mean`, `epoch_seconds`, `elapsed_seconds`, `best_so_far`, `val_per_class_f1` (F1 каждого класса).

Если у модели уже есть веса, её можно обучить снова: `--retrain` (или `RETRAIN=1`) — заново с нуля, `--resume`
(или `RESUME=1`) — продолжить с имеющихся весов (новый цикл из `train.epochs` эпох со скоростью обучения `lr * resume_lr_mult`,
по умолчанию 0.3; веса заменяются, только если выбранная метрика не хуже прежней). Прежние веса и лог не теряются:
они переносятся в `models/archive/` и `runs/<имя>/archive/` с отметкой времени.

## Эксперименты

| Запуск | Описание | micro-F1 (val) | macro-F1 (val) | Обучение (CPU) |
|:--|:--|--:|--:|--:|
| pretrain_cifar10 | предобучение на CIFAR-10 (accuracy на val CIFAR-10, не Симпсонов) | TODO | — | TODO |
| final_dropout | final с Dropout 0.15, 96x96, 25 эпох | TODO | TODO | TODO |
| final_nodropout | то же без Dropout | TODO | TODO | TODO |
| cifar_ft | предобучение на CIFAR-10 + дообучение на Симпсонах, 25 эпох | TODO | TODO | TODO |

Графики: `figures/curves_pretrain_cifar10.png`, `figures/curves_final_dropout.png`, `figures/curves_final_nodropout.png`,
`figures/curves_cifar_ft.png`, `figures/compare_runs.png`, матрицы ошибок и примеры ошибок `figures/confusion_*.png`,
`figures/errors_*.png`.

Что проверяется: (1) вклад Dropout при прочих равных (модель 1 против 2); (2) даёт ли предобучение на другом датасете
выигрыш в macro-F1 по сравнению с обучением с нуля (модель 3 против 1-2).

## Стекинг

Состав задаётся в `configs/stack.yaml`: включён — `enabled: true`; из командной строки — `--members a,b,c` и `--exclude x`;
новая модель добавляется одной строкой (config + weights, необязательный блок `pretrain`). По умолчанию три модели:
final_dropout, final_nodropout, cifar_ft; минимум для стекинга — две (любые две можно выбрать через `--members`). Запасные: cnn_cw, cnn72_cw (CNN с весами классов).

Способы объединения: среднее вероятностей; среднее с поправкой на частоты классов; логистическая регрессия поверх
log-вероятностей с `class_weight="balanced"`. Выбор по macro-F1. Результаты на stack-части: TODO (вставьте вывод
`src.stack fit` или `reports/stack_report.json`, график `figures/stack_per_class_f1.png`).

Оговорка: у редких классов в val и stack по несколько картинок, поэтому macro-F1 шумная (смотрите bootstrap-интервалы).

## Выводы

TODO: помог ли Dropout, помогло ли предобучение на CIFAR-10, что дал стекинг, какие классы путаются по матрице ошибок.

## Посылки на Kaggle

| Описание | Файл весов | Коммит | Public micro-F1 |
|:--|:--|:--|--:|
| TODO (cifar_ft) | models/cifar_ft.pt | TODO | TODO |
| TODO (стекинг) | models/stack_meta.pkl | TODO | TODO |

Порог приёма: публичный micro-F1 строго выше 0.58000.

# CNN Fruits-360 — Тема №9

**Студент:** Огуречников Никита Максимович, группа **МОм-25-1**.

Учебный проект: классификация изображений фруктов и овощей датасета **Fruits-360** (131 класс) с помощью свёрточной нейронной сети (CNN).

Дисциплина «Нейронные сети», вариант выполнения: обучение в **Google Colab (T4 GPU)**, артефакты сохранены локально, модель опубликована в этом репозитории для повторного инференса по raw-ссылке.

## Результаты

| Модель | Test accuracy | Эпох | Время обучения |
|--------|--------------|------|-----------------|
| CNN базовая (4 блока, 32/64/128/256) | **0.9901** | 7 (EarlyStopping, patience=3) | 248.2 с |
| CNN + аугментация (RandomFlip/Rotation/Zoom/Contrast) | 0.9860 | 15 | 870.3 с |

- test loss базовой модели: 0.0419
- classification report: `reports/classification_report.txt`
- матрица ошибок: `reports/confusion_matrix_full.png`, разбор путаницы: `reports/top_confusions.csv`
- сравнение экспериментов (включая FNN из темы №8): `reports/experiments_summary.csv`

## Датасет

[Fruits-360](https://github.com/Horea94/Fruit-Images-Dataset) (90 181 изображение, 131 класс). В git не коммитится (796 МБ), в Colab скачивается напрямую:

```python
!wget -q https://github.com/Horea94/Fruit-Images-Dataset/archive/refs/heads/master.zip
!unzip -q master.zip
```

Локальная копия (для тем №8/№10): `..\Тема №8 FNN - Fruits-360\Fruit-Images-Dataset-master`

## Что в репозитории

```
cnn_fruits360/
├── notebooks/
│   └── cnn_fruits360_colab.ipynb   # отчёт-ноутбук: все 12 разделов методички
├── models/
│   ├── fruits360_cnn_model.keras   # финальная базовая модель (загружается по raw-ссылке)
│   ├── fruits360_cnn_aug.keras     # модель с аугментацией
│   └── class_names.txt             # 131 класс, порядок выхода softmax
├── reports/                        # графики png, метрики CSV, classification report
├── logs/                           # history_base.csv, history_aug.csv, train_time_base.txt
├── README.md
└── requirements.txt
```

## Повторный инференс загруженной моделью (задание 8)

```python
import urllib.request, tensorflow as tf, numpy as np

RAW = "https://raw.githubusercontent.com/NikitaOg/cnn-fruits360/main"
urllib.request.urlretrieve(f"{RAW}/models/fruits360_cnn_model.keras", "m.keras")
urllib.request.urlretrieve(f"{RAW}/models/class_names.txt", "names.txt")

model = tf.keras.models.load_model("m.keras")
class_names = open("names.txt", encoding="utf-8").read().splitlines()

img = tf.image.decode_image(open("test.jpg","rb").read(), channels=3)
img = tf.image.resize(img, [100, 100])[tf.newaxis] / 255.0
pred = class_names[int(np.argmax(model.predict(img)))]
print(pred)
```

## Среда

| Параметр | Значение |
|----------|----------|
| Обучение | Google Colab, T4 GPU |
| TensorFlow | 2.x + Keras 3 (модель в формате `.keras`, не `.h5`) |
| Локально | conda `tf_iris`, Python 3.11 (только дообучение/инференс на CPU) |

## Этапы работы

| Фаза | Содержание | Статус |
|------|-----------|--------|
| 1-2 | Структура проекта, README, requirements | ✅ |
| 3 | Ноутбук: данные, подготовка, CNN с изменённой архитектурой | ✅ |
| 4 | Обучение с замером времени, EarlyStopping(3), 20 эпох | ✅ |
| 5 | Оценка: accuracy, classification report, матрица ошибок | ✅ |
| 6 | predict_image на тестовых изображениях | ✅ |
| 7 | Бонус: аугментация + таблица сравнения экспериментов | ✅ |
| 8 | Сохранение модели + class_names, публикация в GitHub | ✅ |
| 9 | Загрузка модели по raw-ссылке, повторный инференс | ✅ |

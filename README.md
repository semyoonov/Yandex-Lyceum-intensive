# ML Intensive — Yandex Academy (Spring 2026)

## 📂 Структура репозитория

* **`ход_работы.md`** — описание работы
* **`models/`** — архитектуры
* **`saved_plots/`** — графики

## 📊 Эксперименты

### 1. EfficientNet (Baseline)
* **Файл:** `models/efficient_current.py`

![EfficientNet Baseline Loss](./saved_plots/efficient_current_loss.png) ![EfficientNet Baseline Scores](./saved_plots/efficient_current_score.png)

---

### 2. EfficientNet (Dropout 0.3 + Weak Augmentations)
* **Файл:** `models/efficient_dropout03_weak.py`

![EfficientNet Modified Loss](./saved_plots/efficient_dropout03_weak_loss.png) ![EfficientNet Modified Scores](./saved_plots/efficient_dropout03_weak_score.png)

---

### 3. RGB Branch (Score: 0.9488)
* **Файл:** `models/rgb_branch_09488.py`

![RGB Branch Loss](./saved_plots/rgb_branch_09488_loss.png) ![RGB Branch Scores](./saved_plots/rgb_branch_09488_score.png)

---

### 4. Xception (Baseline)
* **Файл:** `models/xception_current.py`

![Xception Baseline Loss](./saved_plots/xception_current_loss.png) ![Xception Baseline Scores](./saved_plots/xception_current_score.png)

---

### 5. Xception (Dropout 0.3 + Weak Augmentations)
* **Файл:** `models/xception_dropout03_weak.py`

![Xception Modified Loss](./saved_plots/xception_dropout03_weak_loss.png) ![Xception Modified Scores](./saved_plots/xception_dropout03_weak_score.png)

---
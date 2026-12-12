# minirt-python

![Результат](docs/screenshot.png)

## Описание
Учебная реализация на Python: Трассировка лучей NumPy, сферы, плоскости, цилиндры, свет и тени.

## Установка и запуск
```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python main.py scenes/three.rt
python main.py scenes/three.rt --no-window --out result.png
```

## Производительность
0.762 с на кадр 800×600; Linux, Python 3.13.5; один фактический замер в среде подготовки, не замер на ПК студента.

## Тесты
`python -m pytest -q`

## Автор
Морозов Владимир Евгеньевич, 24ИТ-МО.

## Статус
Стартовый набор и публичные тесты отсутствуют. Проверки mypy/ruff и оконный режим не подтверждены. GitHub оформляется отдельно.

## Дополнительные возможности
Конусы, цветные источники света, шахматная раскраска, блики и сглаживание.
Параллельный рендеринг полос изображения:

```bash
python main.py scenes/three.rt --workers 4 --specular --samples 2 --no-window --out result.png
```

## Проверки
```bash
python -m pytest -q
python -m mypy --strict minirt main.py
python -m ruff check .
```

## Результаты тестирования

- Pytest: 14 тестов пройдены.
- Mypy strict: ошибок нет.
- Ruff: ошибок нет.

## Производительность

Тестовая сцена: three.rt
Разрешение: 800x600

| Режим | Время |
|---|---:|
| 1 процесс | 0.820 с |
| 4 процесса | 0.572 с |

Ускорение многопроцессного рендеринга: 1.43x.

## Автор

Морозов Владимир Евгеньевич
Группа: 24ИТ-МО

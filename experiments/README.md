# Тени на разных фонах

[Галерея](gallery.html) работает без сервера. Выбери товар, фон и методы. Для сравнения в одном кадре включи «Шторку». Слева и справа можно выбрать любой метод или исходное фото.

![Кружка, геймпад, наушники и кассетный плеер с разными тенями](compare.jpg)

### Одно своё фото

В папке с примером нужны `input.png` и `mask.png` размером 512 × 512. Белая часть маски закрывает товар. Команды запускаются из корня проекта с [зависимостями](../requirements.txt). Для компактных моделей достаточно PyTorch, NumPy, Pillow, SciPy и safetensors. Они работают и на CPU.

```bash
python experiments/methods.py scenes/real/0010 --method ddim-mean --seed 12010 --out experiments/cache/ddim.png
python experiments/methods.py scenes/real/0010 --method unet --out experiments/cache/unet.png
```

### Результаты

| Метод | LPIPS на сканах ↓ | IoU на сканах ↑ | LPIPS в студии ↓ | IoU в студии ↑ | мс на скан |
|---|---:|---:|---:|---:|---:|
| Эллипс (`ellipse`) | 0,0380 | 0,165 | 0,0759 | 0,104 | 34 |
| Проекция силуэта (`projection`) | 0,0248 | 0,416 | 0,0405 | 0,420 | 42 |
| Первая LoRA (`lora`) | 0,0411 | 0,244 | 0,0312 | 0,563 | 782 |
| LoRA по силуэту (`matte`) | 0,0249 | 0,486 | 0,0336 | 0,540 | 810 |
| **U-Net** (`unet`) | **0,0194** | **0,588** | **0,0225** | **0,700** | **10** |
| Диффузия (`ddim`) | 0,0262 | 0,519 | 0,0321 | 0,589 | 28 |
| Диффузия, среднее из 4 (`ddim-mean`) | 0,0231 | 0,531 | 0,0278 | 0,629 | 28 |

[Сканы](metrics/scans-test/) — 24 предмета по четыре ракурса. [Студия](metrics/test/) — 20 форм по пять сцен. Предметы в обучении, валидации и тесте различаются. Для сканов используются те же 16 материалов во всех трёх выборках. У U-Net LPIPS ниже, чем у эллипса, в 90 из 96 сцен со сканами, у DDIM с усреднением в 86. Если сначала усреднить по ракурсам, обе модели выигрывают у эллипса на 23 из 24 предметов. Исключение — наушники с проводом, сцены 0140–0143. На 16 кадрах с техникой у проекции средний LPIPS ниже, чем у U-Net, 0,0268 против 0,0323. Это всего четыре разных предмета.

LPIPS с AlexNet считается в [полосе у основания](../src/shadows.py) на всю ширину. Для IoU берётся весь кадр. Пиксель считается тенью, если сумма каналов RGB уменьшилась больше чем на 5%. Метрики вычислены по PNG. Время усреднено после прогрева по одному кадру, без чтения файлов и расчёта метрик. Геометрические методы работают на CPU, нейросети на A100 80 ГБ. Четыре варианта DDIM обрабатываются одним батчем.

132 кадра с заменённым фоном нужны для визуальной проверки. Это 24 фотографии на пяти фонах и 12 исходных примеров из первого эксперимента. Для одного фото на разных фонах фиксируется начальный шум. Реальной эталонной тени у этих композиций нет.

На [36 фотографиях](metrics/stability.csv) сделано по пять запусков с разными начальными шумами. Для каждого фото усреднены IoU между десятью парами предсказаний. У DDIM получилось 0,687, у DDIM с усреднением четырёх карт — 0,797. На 34 из 36 фотографий тень стала стабильнее. Эта проверка измеряет повторяемость результата.

### Что обучалось

- Вариант `matte` обучает отдельную LoRA с нуля поверх SD 1.5 Inpainting. На время генерации упаковка заменяется одноцветным силуэтом на нейтральном фоне. На исходное фото переносится только относительное затемнение.
- Компактная [U-Net](opacity.py) по маске и двум координатам относительно опоры сразу предсказывает плотность тени на сетке 128 × 128.
- Диффузионная модель дополнительно видит зашумлённую карту тени и уровень шума. На обучении предсказывается чистая карта, на генерации делается 8 шагов DDIM. В `ddim-mean` усредняются четыре карты с разным шумом.
- Сторона света при генерации оценивается по яркости краёв фото. На пёстром фоне это может дать неверное направление. По одному силуэту также трудно определить высоту над столом. Предмет защищён маской, поэтому ошибки вырезания, например ободок у белого флакона, могут остаться на результате.

### Как повторить сравнение

Для рендера нужны [настройки Blender](../README.md). Для обучения и двух вариантов SD нужна CUDA. Если студийные сцены уже есть, первую команду можно пропустить. Подготовленные вырезки реальных товаров лежат в [cutouts](cutouts/).

```bash
python data/render.py --threads 4
python experiments/fetch.py
python experiments/scans.py --threads 4
python experiments/photos.py
python experiments/compare.py --sets scans-test test real rooms photos --methods ellipse projection lora matte unet ddim ddim-mean
python experiments/stability.py
python experiments/gallery.py
```

Проверка каждой генерации прерывает запуск, если хоть один пиксель внутри маски изменился или фон стал светлее. Пути к локальным весам SD задаются через `--model`. Галерея собирается из PNG после полного прогона. Для неё исходники сжимаются в WebP, карты затемнения хранятся отдельно.

Для обучения новых моделей использованы 500 студийных пар и 360 новых пар из 60 сканов. На выбор параметров выделено ещё [50 студийных сцен](metrics/val/) и [48 сцен с 12 сканами](metrics/scans-val/). В [журналах](metrics/train/) сохранены ошибки обучения.

```bash
python experiments/opacity.py --scans --steps 1200 --out experiments/cache/net
python experiments/opacity.py --scans --diffusion --steps 1800 --out experiments/cache/ddim
python experiments/normalize.py
python src/train.py --data experiments/cache/normalized --steps 1200 --batch 4 --out experiments/cache/lora
```

При повторном обучении новые веса остаются в `cache`. Для сравнения использованы `shadow-1200.safetensors` из `net`, `shadow-1800.safetensors` из `ddim` и `lora-1200.safetensors` из `lora`. В проекте они названы `shadow.safetensors`, `diffusion.safetensors` и `matte.safetensors` соответственно.

В таблицах валидации `unet-old` и `ddim-old` обучены на 500 студийных сценах без `--scans`, `silhouette` использует первую LoRA на одноцветном силуэте, `fast` сокращает расчёт новой LoRA с 15 до 8 шагов. Время валидации зависит от параллельной нагрузки.

### Данные

- [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/), Google LLC, L. Downs и соавторы. [96 объектов](objects.json) из [каталога Kubric](https://storage.googleapis.com/kubric-public/assets/GSO/GSO.json). Рендеры с изменёнными ракурсами, светом, фоном и тенями распространяются на условиях [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [YCB Object and Model Set](https://ycb-benchmarks.s3.amazonaws.com/index.html), B. Calli, A. Singh, A. Walsman, S. Srinivasa, P. Abbeel, A. Dollar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). В именах вырезок указаны исходные кадры.
- Фотографии техники Evan-Amos из Wikimedia Commons, общественное достояние. [Xbox](https://commons.wikimedia.org/wiki/File:Xbox-360-S-Controller.png), [eMac](https://commons.wikimedia.org/wiki/File:Apple-eMac-FL.jpg), [Mac mini](https://commons.wikimedia.org/wiki/File:Mac-mini-1st-gen.jpg), [Наушники Sony](https://commons.wikimedia.org/wiki/File:Sony-MDR-CD580-Headphones.jpg), [Panasonic](https://commons.wikimedia.org/wiki/File:Panasonic-sl-sv553j.jpg), [Walkman](https://commons.wikimedia.org/wiki/File:Sony-wm-fx421-walkman.jpg), [iPod](https://commons.wikimedia.org/wiki/File:Ipod-classic-6th-gen.jpg), [Switch](https://commons.wikimedia.org/wiki/File:Nintendo-Switch-Console-Bare-FL-B.jpg).
- У фотографий изменены размер и фон, добавлена тень. Для новых товаров использованы маски [IS-Net](https://github.com/danielgatis/rembg) с уточнением границ. [Материалы и панорамы](studio.py) взяты с [Poly Haven](https://polyhaven.com/license), CC0.
- Базовые веса [Stable Diffusion 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting), CreativeML OpenRAIL-M.

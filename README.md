# PCA and Klemera-Doubal biological age from DNA methylation

Оценка биологического возраста по метилированию ДНК: можно ли объединить метод главных компонент (PCA) и формулу Klemera-Doubal (KDM).

## Что опубликовано

Открытый отчет, код анализа, таблицы результатов и графики. Исходные матрицы метилирования не включены из-за размера. Они доступны в NCBI GEO:

- GSE40279: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279
- GSE87571: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE87571

## Авторство и использование AI

Проект Родиона Фарулева. Расчеты, анализ и текст отчета выполнены AI-ассистентом по его просьбе. Это открытый отчет, а не рецензированная журнальная статья. Научный руководитель не указан как соавтор.

## Главный результат

Комбинация PCA + KDM не является невозможной. Вариант KDM с паспортным возрастом (BA_EC) на ортогональных главных компонентах вырождается: оценка дисперсии биологического возраста получается отрицательной, и формула схлопывается к паспортному возрасту. Вариант KDM без паспортного возраста (BA_E) работает. На независимой когорте GSE87571 (n = 729) после коррекции клеточного состава методом EpiDISH RPC модель PCA + KDM BA_E (K = 50) дала среднюю абсолютную ошибку 7.04 года, против 11.82-15.36 года у регрессионных PC-моделей на тех же компонентах. По точности предсказания паспортного возраста часы Horvath (3.90 года) и CpG ElasticNet (3.44 года) остаются точнее. Преимущество PCA + KDM BA_E в устойчивости к техническому шуму и в меньшем сжатии к среднему при переносе на другую когорту. Данных о смертности в этих наборах нет, поэтому связь с продолжительностью жизни не проверялась.

## Состав

- `report/` - отчет в Markdown и PDF, плюс графики для Markdown
- `src/` - скрипты анализа
- `results/` - таблицы метрик и предсказаний по открытым образцам GEO
- `figures/` - графики
- `data/` - открытые метаданные GEO, референсные таблицы часов и промежуточные таблицы клеточного состава

Скрипты сохраняют исходные пути Windows вида `F:\HUMAN LONGEVITY COMPLETED`. Для повторного запуска их нужно поправить под свою папку. Большие матрицы beta в репозиторий не входят.

## English summary

This repository publishes an open report, analysis code, result tables and figures on combining principal component analysis of Illumina 450K DNA methylation with the Klemera-Doubal method. The work was carried out by an AI assistant at the request of Rodion Farulev, using public GEO datasets GSE40279 and GSE87571. It is not a peer-reviewed paper.

The chronological-age form of KDM (BA_EC) degenerates on orthogonal methylation principal components. The form without chronological age (BA_E) is usable and, on the independent cohort GSE87571, is better calibrated than ordinary regression clocks built on the same components. Direct CpG clocks remain more accurate for chronological age. No mortality data were available, so lifespan prediction was not tested.

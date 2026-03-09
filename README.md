# MOEX Bond Analyzer

Инструмент анализа облигаций на данных ISS API Московской Биржи.

Используемые источники:
- `https://iss.moex.com/iss/engines/stock/markets/bonds/securities.json`
- `https://iss.moex.com/iss/reference/`
- `https://iss.moex.com/iss/index`

Дополнительно (рейтинги):
- `https://iss.moex.com/iss/cci/rating/agg/securities`
- `https://be.broker.ru/trade-api-information-service/api/v1/instruments/by-tickers` (BCS, `creditRating/liquidityRating/bcsScore`)
- `https://smart-lab.ru/q/bonds/`, `https://smart-lab.ru/q/cur_bonds/` (табличные рейтинги, учебный скрейп)

`CCI`-рейтинги чаще всего доступны только подписчикам MOEX. Если доступа нет, можно загрузить локальный CSV с рейтингами.

## Что умеет

- Фильтрация по доходности, сроку до погашения, дюрации, купону, цене.
- Фильтрация по ликвидности (оборот, сделки, интегральный `liquidity_score`).
- Фильтрация по кредитному качеству (листинг + рейтинг).
- Фильтрация по объёму выпуска (`issue_volume_bln`) и минимальному лоту.
- Фильтрация по датам (погашение, следующий купон).
- Фильтрация по особенностям инструмента (оферта, callable, puttable, индексируемость).
- Пресеты стратегий: консервативная, сбалансированная, высокодоходная.
- Режим оценки переоценки/недооценки:
  - `fair_yield_pct` (справедливая доходность),
  - `yield_gap_bps` (отклонение текущей доходности от fair в б.п.),
  - `mispricing_z` (нормированное отклонение),
  - сигналы `Недооценена / Переоценена / Близко к fair`,
  - топы cheap/rich бумаг по текущему фильтрованному срезу.
- DCF-модель:
  - дисконтирование реальных cashflow из `bondization` (`coupons` + `amortizations`),
  - риск-фри кривая по `iss/engines/stock/zcyc/securities`,
  - кредитный spread по peer-группам + надбавки за ликвидность/листинг/NR,
  - `dcf_clean_price_pct`, `dcf_gap_pct`, `dcf_signal`, `implied_pd_*`.
- Источник рейтингов BCS API:
  - загрузка по тикерам через `by-tickers`,
  - поля `creditRating`, `liquidityRating`, `bcsScore`, `bcsScoreColor`,
  - авто-маппинг в внутреннюю шкалу (`RATING`) для фильтрации.
- Источник рейтингов Smart-Lab:
  - ручное обновление кнопкой в UI,
  - локальный кэш в `~/.cache/moexbonds/smartlab_ratings_cache.csv`,
  - категории `OFZ` и `Subfed` автоматически получают `AAA` в учебной логике,
  - в DCF для `OFZ/Subfed` включен `treasury_override` (спред = 0),
  - рекомендованный режим для учебного проекта: обновлять не чаще 1 раза в день.
- Настраиваемые столбцы и экспорт результатов в CSV.

## Методика fair-value (кратко)

Справедливая доходность строится как медиана по peer-группам с каскадным fallback:

1. `валюта + тип эмитента + тип облигации + рейтинг + bucket срока`
2. `валюта + тип эмитента + тип облигации + bucket срока`
3. `валюта + тип облигации + bucket срока`
4. `валюта + bucket срока`
5. `bucket срока` по всему рынку

Где `yield_gap_bps = (ytm_pct - fair_yield_pct) * 100`.

Для fair-модели учитываются только бумаги с базовой проверкой качества данных
(`ytm`, цена и срок в разумных диапазонах), чтобы снизить число ложных экстремумов.

- Положительный `yield_gap_bps`: бумага дешевле peers (потенциально недооценена).
- Отрицательный `yield_gap_bps`: бумага дороже peers (потенциально переоценена).

Это количественный сигнал для скрининга, а не инвестиционная рекомендация.

## Методика DCF (кратко)

- `cashflow`: из `/iss/securities/{secid}/bondization` (если доступно), иначе синтетический график по `NEXTCOUPON`, `COUPONPERIOD`, `COUPONVALUE`, `MATDATE`.
- `risk-free`: интерполяция по доходностям/дюрациям `ZCYC` (MOEX).
- `discount rate(t) = rf(t) + spread_final`.
- `spread_final` = peer-median кредитный спред + ликвидностная надбавка + поправка листинга + поправка для `NR`.
- `fair clean price` сравнивается с рыночной ценой `% от номинала`, формируется `DCF gap`.

Модель нацелена на практичный скрининг. Для сложных бумаг (опционы, нестандартные амортизации, дефолтные сценарии) точность ограничена.

## Secure Storage для BCS Token

Токен хранится в системном keyring (не в репозитории и не в `.env` по умолчанию).

Установка:

```bash
python scripts/bcs_credentials.py set --kind refresh
```

Альтернативы:
- `--kind access` если храните готовый access token.
- Переменные окружения: `BCS_API_ACCESS_TOKEN` или `BCS_API_REFRESH_TOKEN`.

Проверка:

```bash
python scripts/bcs_credentials.py show
```

Очистка:

```bash
python scripts/bcs_credentials.py clear
```

Примечание: маппинг BCS рейтингов в буквенную шкалу (`AA/A/BBB/...`) эвристический и нужен как рабочий fallback, пока нет агентских рейтингов CCI/CSV.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Формат CSV для рейтингов

Поддерживаются колонки (достаточно одной пары идентификатор + рейтинг):

- `SECID` или `ISIN`
- `RATING` (или `RATING_LEVEL`, `RATING_VALUE`)

Пример:

```csv
SECID,RATING
RU000A1025V3,AA-
SU26207RMFS9,AAA
```

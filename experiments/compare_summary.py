"""Summaries of paired development runs. Each scenario has equal weight."""
import csv
from collections import Counter, defaultdict
from statistics import fmean

from ci_agent.observations import write_json


OUTCOMES = ("localized", "verified_repair", "useful_recommendation", "justified_refusal", "passed")
RESOURCES = ("probes", "model_calls", "elapsed_seconds", "reported_tokens")
DIMENSIONS = ("stage", "file", "symbol")


def localization_counts(rows):
    """Counts per attempt. Missing answers stay visible, inapplicable labels stay separate."""
    return {name: dict(Counter(r["localization_" + name] for r in rows
                               if r.get("localization_" + name) is not None)) for name in DIMENSIONS}


def _csv_value(value):
    # Quoting alone does not stop spreadsheets from evaluating formula-like log messages.
    if isinstance(value, str) and value.lstrip().lstrip("\ufeff").lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _metrics(rows):
    result = {}
    for key in OUTCOMES + RESOURCES:
        groups = defaultdict(list)
        for row in rows:
            if row[key] is not None:
                groups[row["case"]].append(row[key])
        runs = sum(map(len, groups.values()))
        value = fmean(fmean(group) for group in groups.values()) if groups else None
        metric = {"cases": len(groups), "runs": runs}
        if key in OUTCOMES:
            metric.update(rate=value, successful_runs=sum(sum(group) for group in groups.values()))
        else:
            metric["mean"] = value
        result[key] = metric
    return result


def _mode(rows, cases):
    available = [row for row in rows if row["supported"]]
    covered = len({row["case"] for row in available})
    statuses = Counter(row["status"] for row in rows)
    costs = [row["cost_usd"] for row in available if row["cost_usd"] is not None]
    return {
        "runs": len(rows), "supported_runs": len(available), "supported_cases": covered,
        "unavailable_runs": len(rows) - len(available),
        "support_rate": covered / cases, "statuses": dict(statuses),
        "evaluation_statuses": dict(Counter(row["evaluation_status"] or "unknown" for row in rows)),
        "provider_errors": statuses["provider_error"],
        "budget_errors": statuses["budget_exhausted"] + statuses["budget_exceeded"],
        "metrics": _metrics(available), "localization": localization_counts(available),
        "costs": {"known_runs": len(costs), "known_usd": sum(costs) if costs else None,
                  "total_usd": sum(costs) if costs and len(costs) == len(available) else None},
    }


def _paired(left, right, *, matching_plans=False):
    def index(rows):
        return {(r["case"], r["repeat"], r["sha"]): r for r in rows if r["supported"] and r["sha"]}

    a, b = index(left), index(right)
    shared = sorted(a.keys() & b.keys())
    if matching_plans:
        shared = [i for i in shared if a[i].get("plans_sha256") and a[i]["plans_sha256"] == b[i].get("plans_sha256")]
    metrics = {}
    for key in OUTCOMES + RESOURCES:
        ids = [i for i in shared if a[i][key] is not None and b[i][key] is not None]
        groups = defaultdict(list)
        for i in ids:
            groups[i[0]].append(i)

        def average(data):
            return fmean(fmean(data[i][key] for i in group) for group in groups.values()) if groups else None

        x, y = average(a), average(b)
        metrics[key] = {"cases": len(groups), "pairs": len(ids), "left": x, "right": y,
                        "right_minus_left": y - x if groups else None}
    return {"cases": len({i[0] for i in shared}), "paired_runs": len(shared), "metrics": metrics}


def _number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _rate(metric):
    return "—" if not metric["cases"] else f'{_number(100 * metric["rate"], 1)} % ({metric["cases"]})'


def _markdown(summary):
    lines = ["# Сравнение способов диагностики CI", "",
             f'Сценариев в отладочной серии — {summary["cases"]}. '
             f'Записей в [таблице запусков](results.csv) — {summary["runs"]}. '
             "Каждая запись содержит ссылку на исходный отчёт. У одной ревизии могут быть разные требования.", ""]
    if "replay" in summary["providers"]:
        lines += ["В режиме Replay ответы модели подготовлены заранее. По ним можно проверить логику агента, "
                  "но нельзя оценить точность работающей модели или стоимость API.", ""]
    lines += ["## Результаты по сценариям", "",
              "Режим A применяет правила. В режиме B модель получает журнал и изменения кода одним запросом. "
              "В C модель выбирает следующую проверку, в D агент ранжирует проверки по прогнозам модели.", "",
              "В скобках указано число поддерживаемых сценариев, для которых применим показатель. "
              "Сначала вычисляется доля успешных повторов каждого сценария, затем среднее этих долей. "
              "Прочерк означает отсутствие данных.", "",
              "| Режим | Охват | Локализация | Исправление | Рекомендация | Обоснованный отказ | Цель достигнута |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, group in summary["modes"].items():
        scores = " | ".join(_rate(group["metrics"][key]) for key in OUTCOMES)
        lines.append(f'| {mode} | {group["supported_cases"]}/{summary["cases"]} | {scores} |')
    if any(any(g["localization"].values()) for g in summary["modes"].values()):
        lines += ["", "## Локализация по отдельным признакам", "",
                  "В первой таблице сохранено строгое совпадение поля `location`. "
                  "Здесь для каждого признака приведено число ответов в порядке "
                  "«совпадение / ошибка / не указано / неприменимо». Учтены отдельные попытки "
                  "с доступной оценкой диагноза. Содержимое правки не используется.", "",
                  "| Режим | Этап | Файл | Параметр или символ |", "| --- | ---: | ---: | ---: |"]
        for mode, group in summary["modes"].items():
            cells = []
            for name in DIMENSIONS:
                counts = group["localization"][name]
                cells.append(" / ".join(str(counts.get(k, 0)) for k in
                             ("match", "mismatch", "missing", "not_applicable")) if counts else "—")
            lines.append(f'| {mode} | ' + ' | '.join(cells) + ' |')
    lines += ["", "## Затраты и ошибки", "",
              "Средние значения рассчитаны с равным весом сценариев. Время внешней оценки исключено. "
              "Ошибки и исчерпание бюджета подсчитаны по запускам. "
              "Стоимость приведена для запусков с известным тарифом и расходом токенов. "
              "В скобках указано число таких запусков.", "",
              "| Режим | Проверки | Запросы к модели | Время, с | Ошибки API | Недоступно | Исчерпан бюджет | Расход, USD |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, group in summary["modes"].items():
        costs = group["costs"]
        expense = f'{_number(costs["known_usd"], 8)} ({costs["known_runs"]})' if costs["known_runs"] else "—"
        means = " | ".join(_number(group["metrics"][k]["mean"], 4 if k == "elapsed_seconds" else 2)
                           for k in ("probes", "model_calls", "elapsed_seconds"))
        lines.append(f'| {mode} | {means} | {group["provider_errors"]} | {group["unavailable_runs"]} | '
                     f'{group["budget_errors"]} | {expense} |')
    if any(group["unavailable_runs"] for group in summary["modes"].values()):
        lines += ["", "Столбец «Недоступно» учитывает запуски, в которых режим не поддерживал сценарий или "
                  "не мог выполниться. Такие запуски исключены из расчёта средних. Ошибки запросов к API "
                  "показаны отдельно."]
    if summary["pairs"]:
        lines += ["", "## Сопоставимые запуски", "",
                  "Пара объединяет одинаковую ревизию одного сценария при одном номере повтора. "
                  "Стрелка показывает значения в порядке режимов. C и D сравнивают способы расследования в целом.", ""]
        pairs = summary["pairs"].copy()
        if "D/D-fixed" in pairs:
            order = pairs["D/D-fixed"]
            same = pairs["D/D-fixed (планы совпали)"] = order["matching_plans"]
            lines += ["При работе с моделью D и D-fixed отправляют отдельные запросы и могут получить разные планы. "
                      "Для оценки порядка выбора проверок отдельно сопоставлены пары, у которых совпали хеши "
                      f'принятых планов. Таких пар — {same["paired_runs"]} из {order["paired_runs"]}.', ""]
        lines += ["| Режимы | Сценарии | Пары | Цель достигнута, % | Проверки | Время, с |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for pair, group in pairs.items():
            values = []
            for key, factor, digits in (("passed", 100, 1), ("probes", 1, 2), ("elapsed_seconds", 1, 4)):
                metric = group["metrics"][key]
                values.append(" → ".join(_number(factor * metric[k], digits) for k in ("left", "right"))
                              if metric["cases"] else "—")
            lines.append(f'| {pair} | {group["cases"]} | {group["paired_runs"]} | {" | ".join(values)} |')
    lines += ["", "Число применимых запусков для каждого показателя и распределение исходов "
              "сохранены в [сводке](summary.json).", ""]
    return "\n".join(lines)


def write_summary(out, rows):
    """Write all unique rows and the same aggregate in machine and reader formats."""
    if not rows:
        raise ValueError("No comparison runs")
    columns = list(rows[0])
    unique = {}
    modes = defaultdict(list)
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("Inconsistent comparison columns")
        key = (row["case"], row["mode"], row["repeat"])
        if key in unique:
            if unique[key] != row:
                raise ValueError(f"Conflicting rows for {key}")
            continue
        unique[key] = row
        modes[row["mode"]].append(row)
    cases = len({r["case"] for r in unique.values()})
    summary = {"cases": cases, "runs": len(unique), "duplicates_ignored": len(rows) - len(unique),
               "providers": sorted({r["provider"] for r in unique.values()}),
               "modes": {mode: _mode(records, cases) for mode, records in modes.items()},
               "pairs": {f"{a}/{b}": _paired(modes[a], modes[b])
                         for a, b in (("C", "D"), ("D", "D-fixed")) if a in modes and b in modes}}
    if "D/D-fixed" in summary["pairs"]:
        summary["pairs"]["D/D-fixed"]["matching_plans"] = _paired(modes["D"], modes["D-fixed"], matching_plans=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in unique.values():
            writer.writerow(_csv_value(row[k]) for k in columns)
    write_json(out / "summary.json", summary)
    (out / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary

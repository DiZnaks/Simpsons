"""Стекинг моделей с честной валидацией (модели берутся из configs/stack.yaml).

ПРОТОКОЛ ВАЛИДАЦИИ (разбиение train / val / stack, см. data.split_indices)
  * train — обучение базовых моделей;
  * val   — выбор эпохи/числа деревьев и гиперпараметров базовых моделей;
  * stack — ТОЛЬКО мета-модель: базовые модели эту часть не видели ни при обучении, ни при выборе эпохи.
Качество стекинга оценивается ВЛОЖЕННОЙ кросс-валидацией на stack-части: во внешних фолдах считается итоговая
оценка, а гиперпараметры (C, tau) и выбор способа объединения подбираются только внутри обучающей части фолда.
Поэтому оценка не завышена подбором. К ней добавляется bootstrap-интервал и сравнение с лучшей одной моделью.

СПОСОБЫ ОБЪЕДИНЕНИЯ: mean (среднее вероятностей), mean_adjust (среднее + поправка на частоты классов, параметр tau),
meta_lr (логистическая регрессия поверх log-вероятностей, class_weight="balanced").

ЛЕГКО МЕНЯТЬ МОДЕЛИ: список members в configs/stack.yaml. enabled: false выключает участника,
--members a,b,c выбирает подмножество из командной строки, --exclude x убирает участника.
python -m src.stack list
python -m src.stack fit     --stack-config configs/stack.yaml --data <данные> [--members a,b,c] [--exclude x]
python -m src.stack predict --stack-config configs/stack.yaml --data <данные> --output submission_stack.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .data import find_sample_submission, load_test_images, prepare_train_val
from .members import build_predictor
from .utils import choose_device, confusion_matrix, f1_scores, load_config, per_class_f1

EPS = 1e-6
MIN_MODELS = 2          # минимальное число участников стекинга
METHODS = ("mean", "mean_adjust", "meta_lr")


# ----------------------------------------------------------------------------- участники
def select_members(cfg: dict, only: str | None, exclude: str | None) -> list[dict]:
    everything = {m["name"]: m for m in cfg["members"]}
    if only:
        names = [n.strip() for n in only.split(",") if n.strip()]
        unknown = [n for n in names if n not in everything]
        if unknown:
            raise ValueError(f"Нет участников {unknown}. Доступны: {list(everything)}")
        members = [everything[n] for n in names]
    else:
        members = [m for m in cfg["members"] if m.get("enabled", True)]
    if exclude:
        skip = {n.strip() for n in exclude.split(",")}
        members = [m for m in members if m["name"] not in skip]
    if len(members) < MIN_MODELS:
        raise ValueError(f"Для стекинга нужно не менее {MIN_MODELS} моделей, сейчас {len(members)}: {[m['name'] for m in members]}")
    return members


def check_weights(members: list[dict]) -> None:
    missing = [m for m in members if not Path(m["weights"]).is_file()]
    if missing:
        names = ",".join(m["name"] for m in missing)
        raise FileNotFoundError(f"Нет весов у моделей {[m['name'] for m in missing]}. Обучите их: "
                                f"python -m src.run train --data $DATA_DIR --models {names}")


def list_members(cfg: dict) -> None:
    for m in cfg["members"]:
        state = "ВКЛ " if m.get("enabled", True) else "выкл"
        ready = "веса есть" if Path(m["weights"]).is_file() else "ВЕСОВ НЕТ"
        pre = f"  [предобучение: {m['pretrain']['weights']}]" if m.get("pretrain") else ""
        print(f"[{state}] {m['name']:16s} {m['config']}  {m['weights']}  ({ready}){pre}")


# ----------------------------------------------------------------------------- метрики и методы
def log_features(prob_list: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.log(np.clip(p, EPS, 1.0)) for p in prob_list], axis=1)


def adjusted_scores(probs: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    return np.log(np.clip(probs, EPS, 1.0)) - tau * np.log(prior)      # штраф частым классам


def scores_of(y: np.ndarray, pred: np.ndarray, n: int) -> dict:
    return f1_scores(confusion_matrix(y, pred, n))


def macro_present(cm: np.ndarray) -> float:
    """macro-F1 по классам, которые есть в выборке (нужно для bootstrap, где часть классов выпадает)."""
    f1 = per_class_f1(cm)
    return float(f1[cm.sum(1) > 0].mean())


def take(prob_list: list[np.ndarray], idx: np.ndarray) -> list[np.ndarray]:
    return [p[idx] for p in prob_list]


def tune_method(name: str, probs: list[np.ndarray], y: np.ndarray, prior: np.ndarray, n: int, meta: dict):
    """Подбор гиперпараметров метода ТОЛЬКО по переданным данным. Возвращает (params, оценка на этих данных)."""
    metric, seed = meta["metric"], meta["seed"]
    if name == "mean":
        return {}, scores_of(y, np.mean(probs, 0).argmax(1), n)
    if name == "mean_adjust":
        best = None
        for tau in meta["tau_grid"]:
            s = scores_of(y, adjusted_scores(np.mean(probs, 0), prior, tau).argmax(1), n)
            if best is None or s[metric] > best[1][metric]:
                best = ({"tau": tau}, s)
        return best
    features = log_features(probs)                      # meta_lr: C выбирается внутренней кросс-валидацией
    folds = StratifiedKFold(meta["inner_folds"], shuffle=True, random_state=seed)
    best = None
    for c_value in meta["C_grid"]:
        pred = cross_val_predict(LogisticRegression(C=c_value, class_weight="balanced", max_iter=3000),
                                 features, y, cv=folds)
        s = scores_of(y, pred, n)
        if best is None or s[metric] > best[1][metric]:
            best = ({"C": c_value}, s)
    return best


def predict_method(name: str, params: dict, train_probs, train_y, test_probs, prior: np.ndarray, n: int):
    """Обучает метод на train-части и предсказывает test-часть. Возвращает (предсказания, обученная мета-модель)."""
    if name == "mean":
        return np.mean(test_probs, 0).argmax(1), None
    if name == "mean_adjust":
        return adjusted_scores(np.mean(test_probs, 0), prior, params["tau"]).argmax(1), None
    clf = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=3000).fit(log_features(train_probs), train_y)
    proba = clf.predict_proba(log_features(test_probs))
    full = np.zeros((len(proba), n))
    full[:, clf.classes_] = proba                        # классы, которых не было в обучении, получают 0
    return full.argmax(1), clf


def nested_cv(probs, y, prior, n, meta):
    """Внешняя оценка всей процедуры (подбор параметров + выбор метода) без утечки."""
    outer = StratifiedKFold(meta["outer_folds"], shuffle=True, random_state=meta["seed"])
    per_method = {m: np.zeros(len(y), dtype=int) for m in METHODS}
    procedure, choices = np.zeros(len(y), dtype=int), []
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        tr_probs, te_probs, inner = take(probs, train), take(probs, test), {}
        for m in METHODS:
            params, inner_score = tune_method(m, tr_probs, y[train], prior, n, meta)
            inner[m] = inner_score
            per_method[m][test] = predict_method(m, params, tr_probs, y[train], te_probs, prior, n)[0]
        pick = max(METHODS, key=lambda m: (inner[m][meta["metric"]], inner[m]["micro_f1"]))
        procedure[test] = per_method[pick][test]
        choices.append(pick)
        print(f"  внешний фолд {fold}/{meta['outer_folds']}: выбран {pick}")
    return per_method, procedure, choices


def bootstrap(y, pred_a, pred_b, n, repeats, seed) -> dict:
    """Парный bootstrap по объектам stack-части: интервалы macro-F1 и разность a - b."""
    rng = np.random.default_rng(seed)
    a_vals, b_vals = [], []
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        a_vals.append(macro_present(confusion_matrix(y[idx], pred_a[idx], n)))
        b_vals.append(macro_present(confusion_matrix(y[idx], pred_b[idx], n)))
    a_vals, b_vals = np.array(a_vals), np.array(b_vals)
    diff = a_vals - b_vals
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"stack_macro_ci95": ci(a_vals), "best_single_macro_ci95": ci(b_vals),
            "diff_mean": float(diff.mean()), "diff_ci95": ci(diff), "p_stack_better": float((diff > 0).mean())}


def plot_per_class(y, classes, preds: dict[str, np.ndarray], path: Path) -> None:
    n = len(classes)
    support = np.bincount(y, minlength=n)
    order = np.argsort(-support)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    width = 0.8 / len(preds)
    for i, (name, pred) in enumerate(preds.items()):
        ax.bar(np.arange(n) + i * width, per_class_f1(confusion_matrix(y, pred, n))[order], width=width, label=name)
    ax.set_xticks(np.arange(n) + 0.4 - width / 2, [f"{classes[c]} ({support[c]})" for c in order], rotation=90, fontsize=6)
    ax.set(ylabel="F1 класса", title="F1 по классам на stack-части (в скобках — число картинок)")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- fit / predict
def collect_member_probs(members: list[dict], data: str, device):
    """Вероятности каждой модели на val и stack + проверка, что у всех одно и то же разбиение."""
    out, reference = [], None
    for member in members:
        predictor, mcfg = build_predictor(member["config"], member["weights"], device, member.get("type"))
        prepared = prepare_train_val(mcfg, data)
        if prepared["classes"] != predictor.classes:
            raise ValueError(f"{member['name']}: список классов не совпадает с сохранённым")
        signature = (prepared["classes"], prepared["train_idx"], prepared["val_idx"], prepared["stack_idx"])
        if reference is None:
            reference = signature
        elif not (reference[0] == signature[0] and all(np.array_equal(a, b) for a, b in zip(reference[1:], signature[1:]))):
            raise ValueError(f"{member['name']}: другое разбиение train/val/stack. "
                             "У всех моделей должны совпадать seed, val_fraction и stack_fraction")
        probs, labels = {}, {}
        for split in ("val", "stack"):
            idx = prepared[f"{split}_idx"]
            if len(idx):
                probs[split] = predictor.proba(prepared["images"][torch.from_numpy(idx)])
                labels[split] = prepared["labels"][idx]
        counts = np.bincount(prepared["labels"][prepared["train_idx"]], minlength=len(prepared["classes"]))
        out.append({"name": member["name"], "probs": probs, "labels": labels, "counts": counts})
        s = scores_of(labels["val"], probs["val"].argmax(1), len(predictor.classes))
        print(f"{member['name']:22s} val: micro {s['micro_f1']:.4f}  macro {s['macro_f1']:.4f}")
        del predictor, prepared
    return out, reference[0]


def fit_stack(args) -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config(args.stack_config)
    members = select_members(cfg, args.members, args.exclude)
    meta = {"metric": cfg.get("selection_metric", "macro_f1"), "seed": 13, "outer_folds": 5, "inner_folds": 3,
            "final_folds": 5, "C_grid": [0.03, 0.1, 0.3, 1.0], "tau_grid": [0.25, 0.5, 0.75, 1.0], "bootstrap": 1000,
            **cfg.get("meta", {})}
    check_weights(members)
    print("Участники стекинга:", [m["name"] for m in members])
    collected, classes = collect_member_probs(members, args.data, choose_device())
    names, n = [c["name"] for c in collected], len(classes)

    protocol = "holdout" if "stack" in collected[0]["probs"] else "legacy_val"
    split = "stack" if protocol == "holdout" else "val"
    if protocol == "legacy_val":
        print("\n!!! ВНИМАНИЕ: в конфигах моделей stack_fraction = 0, отдельной stack-части нет. Мета-модель обучается и "
              "оценивается на val, которая уже использована для выбора эпох базовых моделей: оценка оптимистична.\n"
              "    Для честной валидации поставьте data.stack_fraction: 0.15 во всех конфигах и переобучите модели.")
    probs = [c["probs"][split] for c in collected]
    y = collected[0]["labels"][split]
    prior = np.clip(collected[0]["counts"] / collected[0]["counts"].sum(), EPS, 1.0)
    print(f"\nПротокол: {protocol}; мета-часть: {len(y)} изображений, моделей: {len(probs)}")

    singles = {c["name"]: {"val": scores_of(c["labels"]["val"], c["probs"]["val"].argmax(1), n),
                           split: scores_of(y, c["probs"][split].argmax(1), n)} for c in collected}
    mean_pred = np.mean(probs, 0).argmax(1)
    print("\n--- Вложенная кросс-валидация на мета-части ---")
    per_method, procedure, choices = nested_cv(probs, y, prior, n, meta)

    metric = meta["metric"]
    best_single = max(names, key=lambda k: singles[k][split][metric])
    best_single_pred = probs[names.index(best_single)].argmax(1)
    boot = bootstrap(y, procedure, best_single_pred, n, meta["bootstrap"], meta["seed"])

    print(f"\n=== Результаты на мета-части ({split}) ===")
    for name in names:
        s = singles[name][split]
        print(f"{name:22s} micro {s['micro_f1']:.4f}  macro {s['macro_f1']:.4f}   одна модель")
    print(f"{'mean (без подбора)':22s} micro {scores_of(y, mean_pred, n)['micro_f1']:.4f}  macro {scores_of(y, mean_pred, n)['macro_f1']:.4f}")
    for m in METHODS:
        s = scores_of(y, per_method[m], n)
        print(f"{m + ' (вложенная CV)':22s} micro {s['micro_f1']:.4f}  macro {s['macro_f1']:.4f}")
    proc = scores_of(y, procedure, n)
    print(f"{'ПРОЦЕДУРА СТЕКИНГА':22s} micro {proc['micro_f1']:.4f}  macro {proc['macro_f1']:.4f}   "
          f"(выбор по фолдам: {dict((m, choices.count(m)) for m in set(choices))})")
    print(f"Лучшая одна модель: {best_single}; разность macro-F1 (стекинг − она): {boot['diff_mean']:+.4f}, "
          f"95% ДИ [{boot['diff_ci95'][0]:+.4f}, {boot['diff_ci95'][1]:+.4f}], P(стекинг лучше) = {boot['p_stack_better']:.2f}")

    # Итоговая мета-модель: подбор на всей мета-части (внутренняя CV), обучение на ней же.
    final_meta = {**meta, "inner_folds": meta["final_folds"]}
    tuned = {m: tune_method(m, probs, y, prior, n, final_meta) for m in METHODS}
    winner = max(METHODS, key=lambda m: (tuned[m][1][metric], tuned[m][1]["micro_f1"]))
    params = tuned[winner][0]
    clf = predict_method(winner, params, probs, y, probs, prior, n)[1]
    print(f"Итоговый способ: {winner} {params}")

    out = cfg.get("output", {})
    suffix = f"_{args.tag}" if args.tag else ""

    base_meta = Path(out.get("meta", "models/stack_meta.pkl"))
    meta_path = base_meta.with_name(f"{base_meta.stem}{suffix}{base_meta.suffix}")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "wb") as f:
        pickle.dump({"kind": winner, "params": params, "clf": clf, "prior": prior, "classes": classes,
                     "members": members, "names": names}, f)

    report = {"tag": args.tag, "protocol": protocol, "meta_split": split, "meta_size": int(len(y)),
              "members": names, "selection_metric": metric, "single_models": singles,
              "nested_cv": {m: scores_of(y, per_method[m], n) for m in METHODS},
              "procedure": proc, "fold_choices": choices, "bootstrap_vs_best_single": {"best_single": best_single, **boot},
              "final_method": winner, "final_params": params}
    base_report = Path(out.get("report", "reports/stack_report.json"))
    report_path = base_report.with_name(f"{base_report.stem}{suffix}{base_report.suffix}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    base_fig = Path(out.get("figure", "reports/figures/stack_per_class_f1.png"))
    fig_path = base_fig.with_name(f"{base_fig.stem}{suffix}{base_fig.suffix}")
    plot_per_class(y, classes, {f"лучшая одна: {best_single}": best_single_pred, "стекинг (вложенная CV)": procedure},
                   fig_path)
    print(f"Мета-модель: {meta_path} | отчёт: {report_path} | график: {fig_path}")



def predict_stack(args) -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config(args.stack_config)
    suffix = f"_{args.tag}" if args.tag else ""
    base_meta = Path(cfg.get("output", {}).get("meta", "models/stack_meta.pkl"))
    meta_path = base_meta.with_name(f"{base_meta.stem}{suffix}{base_meta.suffix}")
    with open(meta_path, "rb") as f:
        bundle = pickle.load(f)


    with open(cfg.get("output", {}).get("meta", "models/stack_meta.pkl"), "rb") as f:
        bundle = pickle.load(f)
    classes, device = bundle["classes"], choose_device()
    sample_path = Path(args.sample) if args.sample else find_sample_submission(args.data)
    with sample_path.open(encoding="utf-8-sig", newline="") as f:
        ids = [row["Id"] for row in csv.DictReader(f)]

    probs = []
    for member in bundle["members"]:
        predictor, _ = build_predictor(member["config"], member["weights"], device, member.get("type"))
        if predictor.classes != classes:
            raise ValueError(f"{member['name']}: классы не совпадают")
        probs.append(predictor.proba(load_test_images(predictor.size, args.data, ids)))
        del predictor
    mean_prob = np.mean(probs, axis=0)
    if bundle["kind"] == "mean":
        predicted = mean_prob.argmax(1)
    elif bundle["kind"] == "mean_adjust":
        predicted = adjusted_scores(mean_prob, bundle["prior"], bundle["params"]["tau"]).argmax(1)
    else:
        full = np.zeros((len(ids), len(classes)))
        full[:, bundle["clf"].classes_] = bundle["clf"].predict_proba(log_features(probs))
        predicted = full.argmax(1)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Expected"])
        writer.writerows(zip(ids, (classes[i] for i in predicted)))
    print(f"Стекинг ({bundle['kind']}, модели: {bundle['names']}): {len(ids)} предсказаний -> {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["list", "fit", "predict"])
    parser.add_argument("--stack-config", default="configs/stack.yaml")
    parser.add_argument("--data", default=None)
    parser.add_argument("--members", default=None, help="имена через запятую: использовать именно их (даже выключенные)")
    parser.add_argument("--exclude", default=None, help="имена через запятую: убрать из стека")
    parser.add_argument("--output", default="submission_stack.csv")
    parser.add_argument("--sample", default=None)
    parser.add_argument("--tag", default=None, help="имя эксперимента для сохранения .pkl, .json и .png")

    args = parser.parse_args()
    if args.mode == "list":
        list_members(load_config(args.stack_config))
        return
    if not args.data:
        parser.error("--data обязателен для fit и predict")
    fit_stack(args) if args.mode == "fit" else predict_stack(args)




if __name__ == "__main__":
    main()
    

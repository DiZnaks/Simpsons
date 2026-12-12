"""Выборочное обучение, оценка и предсказание моделей из configs/stack.yaml (без torch: только запускает команды).

  python -m src.run list                                              # модели, их стадии и наличие весов
  python -m src.run train --data D                                    # все включённые модели
  python -m src.run train --data D --models final_dropout,cifar_ft      # только указанные (можно и выключенные)
  python -m src.run train --models cifar_ft --stages pretrain         # только предобучение на CIFAR-10 (данные не нужны)
  python -m src.run train --data D --models cifar_ft --stages train --force   # переобучить только дообучение на Симпсонах
  python -m src.run compare                                           # сводная таблица по включённым моделям
  python -m src.run evaluate --model cifar_ft --data D
  python -m src.run predict  --model cifar_ft --data D --output submission.csv
  python -m src.run weights  --model cifar_ft                          # путь к весам модели (для скриптов)
Стадии: pretrain (предобучение на другом датасете, если у модели есть блок pretrain) и train (обучение на Симпсонах).
Если у стадии уже есть веса: по умолчанию она пропускается; --force (или --retrain) обучает заново (прежние веса и лог
уходят в models/archive/ и runs/<имя>/archive/); --resume продолжает обучение с имеющихся весов (веса обновляются, только если
результат не хуже). --dry-run только печатает команды.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

STAGES = ("pretrain", "train")


def load_members(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["members"]


def pick(members: list[dict], names: str | None) -> list[dict]:
    if not names:
        return [m for m in members if m.get("enabled", True)]
    by_name = {m["name"]: m for m in members}
    chosen = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in chosen if n not in by_name]
    if unknown:
        raise SystemExit(f"Нет моделей {unknown}. Доступны: {list(by_name)}")
    return [by_name[n] for n in chosen]


def stages_of(member: dict) -> list[dict]:
    plan = []
    if member.get("pretrain"):
        pre = member["pretrain"]
        plan.append({"stage": "pretrain", "config": pre["config"], "weights": pre["weights"]})
    plan.append({"stage": "train", "config": member["config"], "weights": member["weights"]})
    return plan


def command(stage: dict, data: str | None, resume: bool = False) -> list[str]:
    py = [sys.executable, "-m"]
    if stage["stage"] == "pretrain":
        cmd = py + ["src.pretrain", "--config", stage["config"], "--weights", stage["weights"]]
    else:
        cmd = py + ["src.train", "--config", stage["config"], "--data", data, "--weights", stage["weights"]]
    return cmd + (["--resume"] if resume else [])


def execute(cmd: list[str], dry: bool) -> None:
    print(">>>", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def cmd_list(args) -> None:
    for m in load_members(args.stack_config):
        state = "ВКЛ " if m.get("enabled", True) else "выкл"
        parts = [f"{s['stage']}: {s['weights']} [{'есть' if Path(s['weights']).is_file() else 'нет'}]"
                 for s in stages_of(m)]
        print(f"[{state}] {m['name']:16s} " + "  ->  ".join(parts))


def cmd_train(args) -> None:
    wanted = [s.strip() for s in args.stages.split(",")] if args.stages else list(STAGES)
    bad = [s for s in wanted if s not in STAGES]
    if bad:
        raise SystemExit(f"Неизвестные стадии {bad}. Доступны: {list(STAGES)}")
    members, done = pick(load_members(args.stack_config), args.models), set()
    print("Модели:", [m["name"] for m in members], "| стадии:", wanted)
    for m in members:
        for stage in stages_of(m):
            if stage["stage"] not in wanted or stage["weights"] in done:
                continue
            if stage["stage"] == "train":
                if not args.data:
                    raise SystemExit("Для стадии train нужен --data (или переменная DATA_DIR)")
                pre = m.get("pretrain")
                if pre and not Path(pre["weights"]).is_file() and "pretrain" not in wanted and not args.dry_run:
                    raise SystemExit(f"{m['name']}: нет весов предобучения {pre['weights']}. "
                                     f"Запустите стадию pretrain: --models {m['name']} --stages pretrain")
            exists = Path(stage["weights"]).is_file()
            if exists and not (args.force or args.resume):
                print(f"--- SKIP {m['name']}/{stage['stage']}: веса уже есть ({stage['weights']}); "
                      "--force (--retrain) обучить заново, --resume продолжить с этих весов")
                continue
            if args.resume and not exists:
                print(f"--- {m['name']}/{stage['stage']}: весов ещё нет, --resume неприменим, обучаем с начала")
            mode = "ПРОДОЛЖЕНИЕ с имеющихся весов" if (args.resume and exists) else (
                "ПОВТОРНОЕ обучение (прежние веса уйдут в архив)" if exists else "обучение")
            print(f"\n=== {m['name']} / {stage['stage']}: {mode} ===")
            execute(command(stage, args.data, resume=args.resume and exists), args.dry_run)
            done.add(stage["weights"])


def run_names(members: list[dict]) -> list[str]:
    names = []
    for m in members:
        with open(m["config"], encoding="utf-8") as f:
            names.append(yaml.safe_load(f)["name"])
    return names


def cmd_compare(args) -> None:
    names = run_names(pick(load_members(args.stack_config), args.models))
    execute([sys.executable, "-m", "src.compare", "--runs", "runs", "--out", "reports", "--only", *names], args.dry_run)


def cmd_single(args, module: str) -> None:
    member = pick(load_members(args.stack_config), args.model)[0]
    if not args.data:
        raise SystemExit("Нужен --data (или переменная DATA_DIR)")
    cmd = [sys.executable, "-m", f"src.{module}", "--config", member["config"], "--data", args.data,
           "--weights", member["weights"]]
    if module == "predict":
        cmd += ["--output", args.output]
    execute(cmd, args.dry_run)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["list", "train", "compare", "evaluate", "predict", "weights"])
    parser.add_argument("--stack-config", default="configs/stack.yaml")
    parser.add_argument("--data", default=os.environ.get("DATA_DIR"))
    parser.add_argument("--models", default=None, help="имена через запятую; по умолчанию — включённые в stack.yaml")
    parser.add_argument("--model", default=None, help="одна модель для evaluate / predict")
    parser.add_argument("--stages", default=None, help="pretrain,train (по умолчанию обе)")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--force", "--retrain", action="store_true", help="обучить заново, даже если веса уже есть")
    parser.add_argument("--resume", action="store_true", help="продолжить обучение с уже имеющихся весов")
    parser.add_argument("--dry-run", action="store_true", help="только напечатать команды")
    args = parser.parse_args()
    if args.force and args.resume:
        parser.error("--force и --resume несовместимы: выберите одно")
    if args.mode in ("evaluate", "predict", "weights") and not args.model:
        parser.error("--model обязателен для evaluate, predict и weights")
    {"list": cmd_list, "train": cmd_train, "compare": cmd_compare,
     "evaluate": lambda a: cmd_single(a, "evaluate"), "predict": lambda a: cmd_single(a, "predict"),
     "weights": lambda a: print(pick(load_members(a.stack_config), a.model)[0]["weights"])}[args.mode](args)


if __name__ == "__main__":
    main()

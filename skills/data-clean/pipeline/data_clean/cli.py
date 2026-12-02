"""Friendly command-line interface. Also available as python -m data_clean."""
import argparse
from pathlib import Path
import sys

import yaml

from .config import ConfigError
from .engine import preflight, run, RunFailed
from .filters import REGISTRY
from .io import json_read


def generate_config(input_path, config_path, output=None, dataset_id=None):
    root, path = Path(input_path).expanduser().resolve(), Path(config_path).expanduser().resolve()
    if path.exists():
        raise ConfigError(f"Config already exists: {path}")
    info = json_read(root / "meta/info.json")
    if info.get("codebase_version") not in {"v2.1", "v3.0"}:
        raise ConfigError("init supports LeRobot v3.0 and v2.1")
    dataset_id = dataset_id or root.name
    cameras = [key for key, spec in info["features"].items() if spec["dtype"] == "video"]
    dataset = {"id": dataset_id, "input": str(root), "adapter": "lerobot", "lerobot_version": "v3" if info["codebase_version"] == "v3.0" else "v2.1", "required_fields": [f for f in ["observation.state", "action"] if f in info["features"]], "cameras": cameras,
               "schema": {"images": {"color_space": "RGB", "pixel_range": [0, 255]}} if cameras else {},
               "output": {"gap_policy": "split", "min_segment_frames": 1, "drop_fields": [], "terminal_action": "preserve"},
               "rules": [{"id": "valid_fields", "name": "required_fields", "on_hit": "drop_episode"}], "transforms": []}
    config = {"version": 1, "run": {"output_dir": str(Path(output).expanduser().resolve()) if output else str(path.parent / "outputs" / "cleaned"), "workers": 1, "dry_run": False}, "datasets": [dataset]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write("# Generated from metadata. Review RGB declaration for your source and add task-specific rules.\n")
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    return path


def parser():
    root = argparse.ArgumentParser(description="LeRobot v3/v2.1 数据清洗：YAML 配置、只读输入、可追溯报告")
    root.add_argument("--version", action="version", version="data-clean 0.1.0")
    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="从数据集元数据生成最小配置")
    init.add_argument("input", help="数据集根目录（包含 meta/info.json）")
    init.add_argument("-o", "--config", default="clean.yaml")
    init.add_argument("--output", help="新的任务输出目录")
    init.add_argument("--id", dest="dataset_id")
    check = sub.add_parser("check", help="预检配置、版本、字段依赖，不运行清洗")
    check.add_argument("config")
    check.add_argument("--dataset", action="append", help="只预检指定 id；文件夹 id 包含清单中的全部子任务")
    scan = sub.add_parser("scan", help="扫描文件夹并生成 LeRobot 根目录文本清单；运行时复用清单")
    scan.add_argument("config")
    execute = sub.add_parser("run", help="运行清洗或只检查")
    execute.add_argument("config")
    execute.add_argument("--dry-run", action="store_true", help="生成检查报告，不导出训练数据")
    execute.add_argument("--output", help="覆盖配置中的输出路径（相对当前目录）")
    execute.add_argument("--workers", type=int)
    execute.add_argument("--quiet", action="store_true")
    execute.add_argument("--dataset", action="append", help="只清洗指定 id，可重复；文件夹 id 复用全部组内参数")
    report = sub.add_parser("report", help="查看任务汇总")
    report.add_argument("output")
    rules = sub.add_parser("rules", help="列出已支持规则及参数")
    rules.add_argument("name", nargs="?")
    demo = sub.add_parser("demo", help="创建小型示范数据和可运行配置")
    demo.add_argument("directory", nargs="?", default="demo")
    demo.add_argument("--video", action="store_true")
    demo.add_argument("--lerobot-version", choices=["v3", "v2.1"], default="v3")
    serve = sub.add_parser("serve", help="启动本机任务/报告 HTTP 服务")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--max-tasks", type=int, default=2)
    serve.add_argument("--roots", action="append", help="限制可视化可读取的目录前缀，可重复指定")
    serve.add_argument("--cache-dir", help="非浏览器兼容源视频的临时转码目录")
    review = sub.add_parser("review", help="查看原始数据或清洗报告（迁移现有可视化工具）")
    review.add_argument("path", nargs="?", help="数据集根目录或清洗任务输出目录")
    review.add_argument("--host", default="127.0.0.1")
    review.add_argument("--port", type=int, default=8765)
    review.add_argument("--max-tasks", type=int, default=2)
    review.add_argument("--roots", action="append")
    review.add_argument("--cache-dir")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "init":
            path = generate_config(args.input, args.config, args.output, args.dataset_id)
            print(f"配置已生成：{path}\n预检：data-clean check {path}\n运行：data-clean run {path}")
        elif args.command == "scan":
            from .collections import scan_manifests
            for group, count in scan_manifests(args.config).items():
                print(f"  {group}: {count} LeRobot roots")
        elif args.command == "check":
            from .config import load_config
            config, inputs = preflight(select_datasets(load_config(args.config), args.dataset))
            print(f"配置有效。输出：{config['run']['output_dir']}")
            groups = {}
            for dataset in config['datasets']:
                data = inputs[dataset['id']]
                group = dataset.get('group_id', dataset['id'])
                total = groups.setdefault(group, [0, 0, 0])
                total[0] += 1
                total[1] += len(data['refs'])
                total[2] += sum(ref.length for ref in data['refs'])
            for group, (roots, episodes, frames) in groups.items():
                print(f"  {group}: {roots} LeRobot roots, {episodes} episodes, {frames} frames")
        elif args.command == "run":
            from .config import load_config
            config = select_datasets(load_config(args.config), args.dataset)
            if args.dry_run:
                config["run"]["dry_run"] = True
            if args.output:
                config["run"]["output_dir"] = str(Path(args.output).expanduser().resolve())
            if args.workers is not None:
                config["run"]["workers"] = args.workers
                config["run"]["max_in_flight"] = 2 * args.workers
            def progress(event):
                if args.quiet:
                    return
                if event["phase"] == "episodes":
                    print(f"[{event['completed']}/{event['total']}] {event['dataset_id']}/{event['source_episode']}: {event['status']}", flush=True)
                else:
                    print(f"{event['phase']}: {event['dataset_id']}", flush=True)
            result = run(config, progress)
            print_summary(result)
            return 0 if result["status"] == "success" else 1
        elif args.command == "report":
            from .report import load_report
            print_summary(load_report(args.output))
        elif args.command == "rules":
            names = [args.name] if args.name else REGISTRY
            for name in names:
                if name not in REGISTRY:
                    raise ConfigError(f"Unknown rule: {name}")
                spec = REGISTRY[name]
                print(yaml.safe_dump({"name": name, "stage": spec.stage, "required_params": list(spec.required), "defaults": spec.defaults, "on_hit": list(spec.actions)}, allow_unicode=True, sort_keys=False).rstrip())
        elif args.command == "demo":
            from .demo import create_demo
            path = create_demo(args.directory, args.video, args.lerobot_version)
            print(f"演示配置：{path}\n运行：data-clean run {path}")
        elif args.command in {"serve", "review"}:
            from .visualization.integration import serve
            serve(args.host, args.port, args.max_tasks, args.roots, args.cache_dir, getattr(args, "path", None))
    except RunFailed as exc:
        print_summary(exc.summary)
        return 1
    except (ConfigError, OSError, ValueError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("任务已中断。", file=sys.stderr)
        return 130
    return 0


def select_datasets(config, selected):
    if selected:
        known = {d['id'] for d in config['datasets']} | {d['group_id'] for d in config['datasets'] if 'group_id' in d}
        unknown = set(selected) - known
        if unknown:
            raise ConfigError(f"Unknown dataset ids: {sorted(unknown)}")
        config['datasets'] = [d for d in config['datasets'] if d['id'] in selected or d.get('group_id') in selected]
    return config


def print_summary(summary):
    print(f"任务状态：{summary['status']} | dry_run={summary['dry_run']}")
    for dsid, data in summary["datasets"].items():
        print(f"  {dsid}: 保留 {data['kept_episodes']}，丢弃 {data['dropped_episodes']}，失败 {data['failed_episodes']}；片段 {data['output_segments']}；帧 {data['input_frames']} → {data['retained_frames']}")
    print(f"报告目录：{summary['output_dir']}")

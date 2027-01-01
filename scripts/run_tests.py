#!/usr/bin/env python
"""テストを fast / full / perf に分けて実行する。設計書 docs/feature-triage-stage0-1-design.md §3.1。

単位はテストファイルで、1 ファイルを 1 つの子プロセスで動かす。結果は .test_cache/results.json に残す。

  full: 全ファイル。「前回合格・skip なし・全体の鍵が同じ」ファイルは実行を省く。
        test_tiers.json の reuse_by_file にあるものだけは、全体の鍵の代わりに、前回の実行で実際に読み込んだコードと入力の鍵で省く
        (子プロセスを使わず、コード以外のファイルを読まないテストに限る)。
  fast: ファイル別の鍵が最後の合格と違うファイルと、記録の無いファイル。slow は外す。
  perf: 速度だけを見るテスト (tests/_perf.py の @perf)。1 本ずつ動かし、合否は記録しない。fast / full では動かさない。

使い方:
  python scripts/run_tests.py --tier {fast,full,perf} [--jobs N] [--only 部分文字列]... [--dry-run]
"""
import argparse
import ast
import concurrent.futures
import glob
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".test_cache"
RESULTS = CACHE_DIR / "results.json"
LOG_DIR = CACHE_DIR / "logs"
TIERS = ROOT / "tests" / "test_tiers.json"

TIMEOUT = 10 * 60
SLOW_TIMEOUT = 30 * 60
WARN_SECONDS = 5 * 60
MARKER = "@@RUN_TESTS_RESULT@@"
ENV_PREFIXES = ("PLATYPUS_", "SHADEWAVE_", "QS_", "NAGI_")
# 全体の鍵に入れないもの。test_tiers.json は上限時間と fast の選択だけを決め、テストの結果を変えない
KEY_EXCLUDE = ("status/", ".test_cache/", "tests/test_tiers.json")


# ---------------------------------------------------------------- 子プロセス

def _first_line(traceback_text):
    """traceback から「例外名: 1 行目」を取り出す。"""
    lines = traceback_text.rstrip().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Traceback")]
    for line in lines[starts[-1] + 1 if starts else 0:]:
        if line and not line[0].isspace():
            if line.endswith(": "):         # numpy の assert は 1 行目が空
                line += next((x.strip() for x in lines[lines.index(line) + 1:] if x.strip()), "")
            return line[:300]
    return lines[-1][:300] if lines else ""


def _tests(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _tests(test)
        else:
            yield test


def _is_perf(test):
    return bool(getattr(test, "perf_test", False)
                or getattr(getattr(test, getattr(test, "_testMethodName", ""), None), "perf_test", False))


def child(module, perf):
    """1 つのテストモジュールを unittest で実行し、結果を JSON 1 行で出す。perf: 速度だけを見るテストか、それ以外か。"""
    sys.argv = ["run_tests-child", module]
    if "" not in sys.path:
        sys.path.insert(0, "")
    try:
        suite = unittest.defaultTestLoader.loadTestsFromName(module)
    except unittest.SkipTest as e:      # モジュール全体の skip
        out = {"ran": 0, "failed": {}, "skipped": {module: str(e)[:300]}}
    else:
        suite = unittest.defaultTestLoader.suiteClass(t for t in _tests(suite) if _is_perf(t) == perf)
        result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
        failed = {t.id(): _first_line(tb) for t, tb in result.failures + result.errors}
        failed.update({t.id(): "unexpected success" for t in result.unexpectedSuccesses})
        skipped = {t.id(): str(reason)[:300] for t, reason in result.skipped}
        out = {"ran": result.testsRun, "failed": failed, "skipped": skipped}
    loaded = {os.path.relpath(f, ROOT) for f in (getattr(m, "__file__", None) for m in list(sys.modules.values()))
              if f and f.startswith(f"{ROOT}{os.sep}")}
    out["loaded"] = sorted(f for f in loaded if not f.startswith((".pixi/", "external/")))
    sys.stderr.flush()
    print("\n" + MARKER + json.dumps(out), flush=True)
    sys.exit(1 if out["failed"] else 0)


_live = set()
_live_lock = threading.Lock()


def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_file(name, timeout, perf=False):
    """子プロセスを動かして記録 (鍵を除く) を返す。"""
    module = name[:-3]
    log = LOG_DIR / f"{module}{'.perf' if perf else ''}.log"
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'tests'}"}
    code = f"import runpy, sys; runpy.run_path({str(pathlib.Path(__file__).resolve())!r})['child'](sys.argv[1], {perf})"
    start = time.time()
    # パイプではなくファイルに出す (テストが残したワーカーがパイプを握ると、読み終わらない)
    with open(log, "wb") as f:
        proc = subprocess.Popen([sys.executable, "-u", "-c", code, module], cwd=ROOT, env=env,
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
        with _live_lock:
            _live.add(proc.pid)
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _kill_group(proc.pid)       # 時間切れの本体と、テストが残した子プロセス
            proc.wait()
            with _live_lock:
                _live.discard(proc.pid)
    seconds = round(time.time() - start, 1)

    out = None
    for line in log.read_bytes().decode("utf-8", "replace").splitlines():
        if line.startswith(MARKER):
            out = json.loads(line[len(MARKER):])
    ran = out["ran"] if out else 0
    failed = out["failed"] if out else {}
    skipped = out["skipped"] if out else {}
    if timed_out:
        failed[module] = f"TIMEOUT: {timeout} 秒の上限を超えた"
    elif out is None:
        failed[module] = f"CRASH: 結果を出さずに終了した (終了コード {proc.returncode})"
    elif proc.returncode != 0 and not failed:
        failed[module] = f"CRASH: 結果を出したあと終了コード {proc.returncode} で終了した"
    elif ran == 0 and not skipped and not failed:
        failed[module] = "NO TESTS: 1 件も実行されなかった"
    return {"ok": not failed, "ran": ran, "failed": failed, "skipped": skipped, "seconds": seconds,
            "loaded": out["loaded"] if out else []}


# ---------------------------------------------------------------- 鍵

def _git(args, cwd=ROOT):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(cwd), *args],
                          capture_output=True, text=True, check=True).stdout


def repo_files():
    """git が追跡中のファイルと、未追跡で無視対象でないファイル。"""
    out = _git(["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    return sorted({p for p in out.split("\0") if p and not p.startswith(KEY_EXCLUDE)})


_digests = {}


def digest(rel):
    if rel not in _digests:
        path = ROOT / rel
        _digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "-"
    return _digests[rel]


def _hash(parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", "surrogateescape") + b"\0")
    return h.hexdigest()


def fingerprint():
    """環境の指紋。値はハッシュにだけ使い、表示しない。"""
    parts = [platform.python_version()]
    parts += sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()})
    for ext in sorted((ROOT / "external").glob("*")):
        if (ext / ".git").exists():
            parts += [ext.name, _git(["rev-parse", "HEAD"], ext).strip(),
                      _git(["status", "--porcelain"], ext), _git(["diff", "HEAD"], ext)]
    for so in sorted(glob.glob(str(ROOT / "effect_backends" / "*.so"))):
        rel = os.path.relpath(so, ROOT)
        parts += [rel, digest(rel)]
    parts += [f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)]
    parts.append(digest("scripts/run_tests.py"))
    return _hash(parts)


def input_stats(patterns):
    """リポジトリの外にある入力の、名前・大きさ・更新時刻。"""
    paths = sorted(p for pattern in patterns for p in glob.glob(os.path.expanduser(pattern)))
    return [f"{p}:{os.stat(p).st_size}:{os.stat(p).st_mtime_ns}" for p in paths]


def tree_key(files, env_key):
    return _hash([env_key] + [f"{p}:{digest(p)}" for p in files])


# ---------------------------------------------------------------- 依存 (fast の選択用)

def _module_files(name, importer_dir):
    """モジュール名に当たるリポジトリ内の .py (親パッケージの __init__ を含む)。"""
    parts = name.split(".")
    for base in (importer_dir, ROOT, ROOT / "tests", ROOT / "scripts"):
        found = []
        path = base
        for i, part in enumerate(parts):
            path = path / part
            if (path / "__init__.py").is_file():
                found.append(path / "__init__.py")
            if i == len(parts) - 1 and path.with_suffix(".py").is_file():
                found.append(path.with_suffix(".py"))
        if found:
            return found
    return []


def _imports(tree, path):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield from _module_files(alias.name, path.parent)
        elif isinstance(node, ast.ImportFrom):
            base = path.parent
            for _ in range(node.level - 1):
                base = base.parent
            prefix = f"{node.module}." if node.module else ""
            if node.module:
                yield from _module_files(node.module, base)
            for alias in node.names:
                yield from _module_files(prefix + alias.name, base)


_parsed = {}


def _parse(path):
    """(import で届く .py, 文字列定数, 静的に求められないか)。"""
    if path not in _parsed:
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError):
            _parsed[path] = (set(), [], True)
            return _parsed[path]
        deps = set(_imports(tree, path))
        strings, dynamic = [], False
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.append(node.value)
                if "import " in node.value and "\n" in node.value:     # 別プロセスで動かすコード
                    try:
                        deps |= set(_imports(ast.parse(textwrap.dedent(node.value)), path))
                    except (SyntaxError, ValueError):
                        pass
            elif isinstance(node, ast.Call):
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if called in ("glob", "rglob", "iglob", "spec_from_file_location", "run_path", "run_module"):
                    dynamic = True
                elif called in ("import_module", "__import__"):
                    dynamic |= not (node.args and isinstance(node.args[0], ast.Constant))
            elif isinstance(node, ast.JoinedStr):       # 組み立てたファイル名
                dynamic |= any(isinstance(v, ast.Constant) and re.search(r"\.(py|kv|json)\b", str(v.value))
                               for v in node.values)
        _parsed[path] = (deps, strings, dynamic)
    return _parsed[path]


def file_deps(test_path, by_name):
    """テストが依存するリポジトリ内のファイル (相対パス) と、毎回選ぶべきか。"""
    deps, todo, dynamic = set(), [test_path], False
    while todo:
        path = todo.pop()
        if path in deps:
            continue
        deps.add(path)
        imported, strings, is_dynamic = _parse(path)
        todo.extend(imported)
        # 文字列に出るファイル名と、静的に求められない書き方は、テスト側のコードだけを見る
        if path.parent == ROOT / "tests":
            dynamic |= is_dynamic
            for s in strings:
                for token in re.findall(r"[\w\-./]+\.\w+", s):
                    for rel in by_name.get(token.rsplit("/", 1)[-1], ()):
                        named = ROOT / rel
                        if named.suffix == ".py":
                            todo.append(named)
                        else:
                            deps.add(named)
    return sorted(os.path.relpath(p, ROOT) for p in deps), dynamic


# ---------------------------------------------------------------- 記録と実行

def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_result(name, record):
    """読み直し → 併合 → os.replace。消えたテストファイルの記録は落とす。"""
    results = load_json(RESULTS, {})
    results[name] = record
    results = {n: r for n, r in sorted(results.items()) if (ROOT / "tests" / n).is_file()}
    tmp = RESULTS.with_name(f"{RESULTS.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, RESULTS)


def run_perf(names, args):
    """速度だけを見るテスト。負荷で値が変わるので、合否を results.json に残さない。"""
    print(f"段: perf  {len(names)} ファイル、{args.jobs} 並列  負荷平均 {os.getloadavg()[0]:.1f} "
          f"(高いと失敗しやすい)", flush=True)
    if args.dry_run:
        print("\n".join(f"  {n}" for n in names))
        return 0
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for name, r in zip(names, pool.map(lambda n: run_file(n, SLOW_TIMEOUT, perf=True), names)):
            failed += not r["ok"]
            print(f"{'PASS' if r['ok'] else 'FAIL'} {name} {r['seconds']}s (実行 {r['ran']})", flush=True)
            for test_id, message in r["failed"].items():
                print(f"  {test_id} :: {message}", flush=True)
    print(f"失敗したファイル {failed}。測った値は {LOG_DIR.relative_to(ROOT)}/*.perf.log")
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description="テストを fast / full / perf に分けて実行する")
    parser.add_argument("--tier", choices=("fast", "full", "perf"), required=True)
    parser.add_argument("--jobs", type=int, help="既定は 4。perf は 1")
    parser.add_argument("--only", action="append", default=[], help="ファイル名にこの文字列を含むものだけ")
    parser.add_argument("--dry-run", action="store_true", help="実行する本数と見込み時間だけを出す")
    args = parser.parse_args()
    args.jobs = args.jobs or (1 if args.tier == "perf" else 4)
    started = time.time()

    names = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))
    names = [n for n in names if not args.only or any(s in n for s in args.only)]
    if not names:
        parser.error("対象のテストファイルが無い")
    tiers = load_json(TIERS, {})
    slow, by_file = tiers.get("slow", {}), tiers.get("reuse_by_file", {})
    if args.tier == "perf":
        return run_perf([n for n in names if "from _perf import perf" in (ROOT / "tests" / n).read_text(encoding="utf-8")],
                        args)
    results = load_json(RESULTS, {})

    files = repo_files()
    env_key = fingerprint()
    all_key = tree_key(files, env_key)
    by_name = {}
    for rel in files:
        by_name.setdefault(rel.rsplit("/", 1)[-1], []).append(rel)

    def file_key(name, env_key, loaded):
        if name not in by_file:
            return tree_key(deps_of[name], env_key)
        return _hash([tree_key(loaded, env_key)] + input_stats(by_file[name])) if loaded else ""

    selected, keys, deps_of, reused, excluded, always = [], {}, {}, [], [], []
    for name in names:
        deps_of[name], dynamic = file_deps(ROOT / "tests" / name, by_name)
        record = results.get(name)
        keys[name] = file_key(name, env_key, (record or {}).get("loaded"))
        if args.tier == "full":
            same = record and (keys[name] and record["file_key"] == keys[name] if name in by_file
                               else record["all_key"] == all_key)
            if same and record["ok"] and not record["skipped"]:
                reused.append(name)
            else:
                selected.append(name)
        elif dynamic or not record or not record["ok"] or record["file_key"] != keys[name]:
            if name in slow:
                excluded.append(name)
            else:
                selected.append(name)
                if dynamic:
                    always.append(name)

    seconds = [results[n]["seconds"] for n in selected if n in results]
    estimate = max(sum(seconds) / args.jobs, max(seconds, default=0))
    print(f"段: {args.tier}  対象 {len(names)} ファイル  実行する {len(selected)}  再利用 {len(reused)}  "
          f"slow で外す {len(excluded)}  (依存が静的に求まらず毎回選ぶ {len(always)})")
    print(f"見込み: 約 {estimate:.0f} 秒 (記録の合計 {sum(seconds):.0f} 秒、{args.jobs} 並列。"
          f"記録の無いファイル {len(selected) - len(seconds)} 本は含まない)", flush=True)
    if args.dry_run:
        for name in selected:
            print(f"  {name}" + (" (毎回)" if name in always else ""))
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    done = {}
    # 長いものから始める (記録の無いものは先頭)
    order = sorted(selected, key=lambda n: -results.get(n, {}).get("seconds", float("inf")))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs)
    try:
        futures = {pool.submit(run_file, n, SLOW_TIMEOUT if n in slow else TIMEOUT): n for n in order}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name = futures[future]
            record = done[name] = future.result()
            # 鍵は、実行中にソースが変わらなかったと分かってから書く (それまでの合格は再利用しない)
            save_result(name, {**record, "all_key": "", "file_key": ""})
            print(f"[{i}/{len(order)}] {'PASS' if record['ok'] else 'FAIL'} {name} {record['seconds']}s "
                  f"(実行 {record['ran']}, 失敗 {len(record['failed'])}, skip {len(record['skipped'])})", flush=True)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        with _live_lock:
            for pid in _live:
                _kill_group(pid)
        raise
    pool.shutdown()

    before = {n: file_key(n, env_key, r["loaded"]) for n, r in done.items()}
    _digests.clear()
    env_now = fingerprint()
    all_now = tree_key(repo_files(), env_now)
    for name, record in done.items():
        same = file_key(name, env_now, record["loaded"]) == before[name]
        save_result(name, {**record, "all_key": all_key if all_now == all_key else "",
                           "file_key": before[name] if same else ""})
    if all_now != all_key:
        print("警告: 実行中にソースか環境が変わった。変わったものに依存する結果は、次回に再利用しない")

    failed = [n for n, r in done.items() if not r["ok"]]
    print(f"\n段: {args.tier}  所要 {time.time() - started:.0f} 秒  実行 {len(done)} ファイル / "
          f"{sum(r['ran'] for r in done.values())} テスト  再利用 {len(reused)} ファイル")
    print(f"失敗したファイル {len(failed)}、skip を含むファイル {sum(bool(r['skipped']) for r in done.values())}")
    for title, field in (("失敗", "failed"), ("skip", "skipped")):
        for name in sorted(done):
            for test_id, message in done[name][field].items():
                print(f"{title}: {name} :: {test_id} :: {message}")
    for name in excluded:
        print(f"外した (slow): {name}")
    for name in sorted(done):
        if done[name]["seconds"] > WARN_SECONDS and not slow.get(name):
            print(f"警告: {name} が {done[name]['seconds']} 秒。tests/test_tiers.json の slow に理由を書く")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

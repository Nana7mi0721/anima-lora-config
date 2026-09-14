#!/usr/bin/env python3
"""Anima LoRA 训练环境探测脚本。

只用 Python 标准库，跨平台（Windows / Linux / macOS）。
把探测到的环境事实以 JSON 输出到 stdout，供 agent 写入环境缓存文件。

用法示例：
    python probe_env.py --trainer-dir /path/to/Anima-Standalone-Trainer --models-dir /path/to/models
    python probe_env.py --json-only
    python probe_env.py --search-root /home/user --search-root /opt

设计原则：
- 任何一项探测失败都不报错退出，只是该项为 null，并记入 "warnings"。
- 不写入任何文件，只输出结果（写缓存由 agent 负责，便于用户先审阅）。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)


def run(cmd: list[str], timeout: int = 20) -> str | None:
    """执行命令并返回 stdout；失败返回 None。"""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        if p.returncode != 0:
            return None
        return p.stdout.strip()
    except Exception:
        return None


def find_on_path(name: str) -> str | None:
    return shutil.which(name)


# ---------------------------------------------------------------- 系统

def probe_os() -> dict:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "platform": platform.platform(),
    }


def probe_ram_gb() -> float | None:
    """返回物理内存总量（GB，保留一位小数）。"""
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / 1024**3, 1)
            warn("Windows 内存探测失败（GlobalMemoryStatusEx）")
            return None

        if system == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / 1024**2, 1)
            warn("未在 /proc/meminfo 找到 MemTotal")
            return None

        if system == "Darwin":
            out = run(["sysctl", "-n", "hw.memsize"])
            if out and out.isdigit():
                return round(int(out) / 1024**3, 1)
            warn("macOS 内存探测失败（sysctl hw.memsize）")
            return None
    except Exception as exc:
        warn(f"内存探测异常：{exc}")
    return None


# ---------------------------------------------------------------- GPU

def probe_gpus() -> list[dict]:
    """通过 nvidia-smi 探测 NVIDIA 显卡。"""
    if not find_on_path("nvidia-smi"):
        warn("未找到 nvidia-smi：无法探测 NVIDIA 显卡（非 N 卡或未装驱动）")
        return []

    out = run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        warn("nvidia-smi 执行失败或无输出")
        return []

    gpus: list[dict] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name, mem, driver = parts[0], parts[1], parts[2]
        try:
            mem_mib = int(float(mem))
        except ValueError:
            mem_mib = None
        gpus.append(
            {
                "name": name,
                "vram_mib": mem_mib,
                "vram_gb": round(mem_mib / 1024, 1) if mem_mib else None,
                "driver": driver,
            }
        )
    return gpus


# ---------------------------------------------------------------- Trainer

TRAINER_MARKER = "anima_train_network.py"
TRAINER_HINTS = ["Anima-Standalone-Trainer", "anima-standalone-trainer"]


def looks_like_trainer(path: Path) -> bool:
    return (path / TRAINER_MARKER).is_file()


def probe_trainer(trainer_dir: str | None, search_roots: list[str]) -> dict:
    result: dict = {"path": None, "entry_script": None, "venv": None, "found_by": None}

    candidates: list[Path] = []
    if trainer_dir:
        candidates.append(Path(trainer_dir).expanduser())
    if env := os.environ.get("ANIMA_TRAINER_DIR"):
        candidates.append(Path(env).expanduser())

    for root in search_roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        for hint in TRAINER_HINTS:
            candidates.append(base / hint)
        # 也扫一层直接子目录
        try:
            for child in base.iterdir():
                if child.is_dir() and looks_like_trainer(child):
                    candidates.append(child)
        except OSError:
            pass

    for cand in candidates:
        if cand.is_dir() and looks_like_trainer(cand):
            result["path"] = str(cand)
            result["entry_script"] = str(cand / TRAINER_MARKER)
            result["found_by"] = "argument/env/search"
            break
    else:
        if trainer_dir:
            warn(f"指定的 trainer 目录不含 {TRAINER_MARKER}：{trainer_dir}")
        else:
            warn("未定位到 Anima-Standalone-Trainer（可用 --trainer-dir 指定）")

    # venv
    if result["path"]:
        tdir = Path(result["path"])
        for sub, activate in (
            ("venv", "Scripts/Activate.bat"),
            ("venv", "bin/activate"),
            (".venv", "Scripts/Activate.bat"),
            (".venv", "bin/activate"),
        ):
            candidate = tdir / sub
            if candidate.is_dir():
                act = candidate / activate
                result["venv"] = {
                    "dir": str(candidate),
                    "activate": str(act) if act.is_file() else None,
                    "python": str(
                        candidate
                        / ("Scripts/python.exe" if activate.endswith(".bat") else "bin/python")
                    ),
                }
                break
    return result


def probe_torch(venv_python: str | None) -> dict:
    """在指定解释器里探测 torch / cuda / flash-attn。"""
    info: dict = {"python_version": None, "torch": None, "cuda": None,
                  "cuda_available": None, "flash_attn": None, "interpreter": None}

    interpreter = venv_python if venv_python and Path(venv_python).is_file() else sys.executable
    info["interpreter"] = interpreter

    snippet = (
        "import json,sys\n"
        "out={'python_version':sys.version.split()[0]}\n"
        "try:\n"
        "    import torch\n"
        "    out['torch']=torch.__version__\n"
        "    out['cuda']=torch.version.cuda\n"
        "    out['cuda_available']=bool(torch.cuda.is_available())\n"
        "    if torch.cuda.is_available():\n"
        "        out['gpu_torch']=torch.cuda.get_device_name(0)\n"
        "except Exception as e:\n"
        "    out['torch_error']=str(e)[:200]\n"
        "try:\n"
        "    import flash_attn\n"
        "    out['flash_attn']=getattr(flash_attn,'__version__','unknown')\n"
        "except Exception as e:\n"
        "    out['flash_attn_error']=str(e)[:200]\n"
        "print(json.dumps(out))\n"
    )
    out = run([interpreter, "-c", snippet], timeout=120)
    if not out:
        warn(f"无法在解释器中探测 torch/flash-attn：{interpreter}")
        return info

    try:
        data = json.loads(out.splitlines()[-1])
    except Exception as exc:
        warn(f"torch 探测输出解析失败：{exc}")
        return info

    info["python_version"] = data.get("python_version")
    info["torch"] = data.get("torch")
    info["cuda"] = data.get("cuda")
    info["cuda_available"] = data.get("cuda_available")
    info["flash_attn"] = data.get("flash_attn")
    if data.get("torch_error"):
        warn(f"torch 导入失败：{data['torch_error']}")
    if data.get("flash_attn_error"):
        info["flash_attn"] = None
    return info


def probe_models(models_dir: str | None) -> dict:
    """在模型目录里找 Anima 三件权重。"""
    result: dict = {"dir": None, "files": {}, "complete": False}
    if not models_dir:
        return result

    base = Path(models_dir).expanduser()
    if not base.is_dir():
        warn(f"模型目录不存在：{models_dir}")
        return result
    result["dir"] = str(base)

    patterns = {
        "dit": ["anima-base", "anima_base", "anima-v", "anima_v"],
        "qwen3": ["qwen_3", "qwen3", "qwen-3"],
        "vae": ["qwen_image_vae", "qwen-image-vae", "qwenimagevae"],
    }
    files = [f for f in base.iterdir() if f.is_file()]
    for key, needles in patterns.items():
        for f in files:
            low = f.name.lower()
            if any(n in low for n in needles) and low.endswith((".safetensors", ".gguf", ".ckpt", ".pt")):
                result["files"][key] = str(f)
                break

    result["complete"] = all(k in result["files"] for k in ("dit", "qwen3", "vae"))
    if result["files"] and not result["complete"]:
        missing = [k for k in ("dit", "qwen3", "vae") if k not in result["files"]]
        warn(f"模型目录中未识别到：{', '.join(missing)}（文件名可能不同，请人工确认）")
    return result


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="探测 Anima LoRA 训练环境")
    ap.add_argument("--trainer-dir", help="Anima-Standalone-Trainer 安装目录")
    ap.add_argument("--models-dir", help="存放 DiT/Qwen3/VAE 权重的目录")
    ap.add_argument("--search-root", action="append", default=[],
                    help="搜索 trainer 的根目录，可重复指定")
    ap.add_argument("--json-only", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    trainer = probe_trainer(args.trainer_dir, args.search_root)
    venv_python = (trainer.get("venv") or {}).get("python")

    report = {
        "os": probe_os(),
        "ram_gb": probe_ram_gb(),
        "gpus": probe_gpus(),
        "trainer": trainer,
        "runtime": probe_torch(venv_python),
        "models": probe_models(args.models_dir),
        "warnings": WARNINGS,
    }

    if args.json_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    # 人类可读摘要
    print("=== Anima LoRA 训练环境探测 ===")
    print(f"OS        : {report['os']['system']} {report['os']['release']} ({report['os']['machine']})")
    print(f"内存      : {report['ram_gb']} GB" if report["ram_gb"] else "内存      : 未知")
    if report["gpus"]:
        for g in report["gpus"]:
            print(f"GPU       : {g['name']} / {g['vram_gb']} GB / driver {g['driver']}")
    else:
        print("GPU       : 未探测到 NVIDIA 显卡")
    print(f"Trainer   : {report['trainer']['path'] or '未找到'}")
    if report["trainer"].get("venv"):
        print(f"venv      : {report['trainer']['venv']['dir']}")
    rt = report["runtime"]
    print(f"Python    : {rt['python_version']}  ({rt['interpreter']})")
    print(f"torch     : {rt['torch']}  (cuda {rt['cuda']})")
    print(f"CUDA 可用 : {rt['cuda_available']}")
    print(f"flash-attn: {rt['flash_attn'] or '未安装'}")
    if report["models"]["dir"]:
        print(f"模型目录  : {report['models']['dir']} (完整={report['models']['complete']})")
        for k, v in report["models"]["files"].items():
            print(f"  {k:6s}: {v}")
    if report["warnings"]:
        print("\n--- 警告 ---")
        for w in report["warnings"]:
            print(f"  ! {w}")
    print("\n（用 --json-only 获取机器可读输出）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

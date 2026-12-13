"""
Donanım ve yazılım ortamı bilgisi — föy bunların raporda belirtilmesini istiyor.
"""
import json
import platform

import psutil


def _cpu_model():
    # Linux'ta /proc/cpuinfo en doğru CPU adını verir; diğer sistemlerde platform modülüne düşülür.
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _gpu_info():
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (FileNotFoundError, Exception):
        pass
    return "Yok / kullanılmadı (tüm deneyler CPU üzerinde)"


def collect_system_info():
    import codecarbon
    import numpy
    import pandas
    import sklearn

    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": _cpu_model(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "gpu": _gpu_info(),
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "codecarbon": codecarbon.__version__,
        "psutil": psutil.__version__,
        "threads_used": 1,
    }


def save_system_info(path):
    info = collect_system_info()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info

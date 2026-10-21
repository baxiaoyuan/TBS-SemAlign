#!/usr/bin/env python3
from __future__ import annotations

import json
import platform
import shutil

import cv2
import numpy
import torch


def main() -> None:
    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "aria2c": shutil.which("aria2c"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for full TBSV6 training")


if __name__ == "__main__":
    main()


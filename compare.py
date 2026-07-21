#!/usr/bin/env python3
"""入口脚本: 比较两张手写照片的字体相似度。

用法:
    python3 compare.py 照片A.jpg 照片B.jpg
    python3 compare.py 照片A.jpg 照片B.jpg --json
    python3 compare.py 照片A.jpg 照片B.jpg --debug-dir output/debug
"""
import sys

from hwsim.cli import main

if __name__ == "__main__":
    sys.exit(main())

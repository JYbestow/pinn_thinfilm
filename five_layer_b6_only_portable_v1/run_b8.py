"""B8 启动器：固定使用层查询跨尺度解码器，不会误启动 B4-W 或 B6。"""

from __future__ import annotations

import sys

from run_five_layer_b4w import main


if __name__ == "__main__":
    if "--model" in sys.argv:
        raise SystemExit("B8 启动器已固定为 b8_layer_query；请不要额外传入 --model。")
    sys.argv[1:1] = ["--model", "b8_layer_query"]
    main()

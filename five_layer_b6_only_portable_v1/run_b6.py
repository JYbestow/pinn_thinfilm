"""B6-only 启动器：固定使用门控 FPN，不会误启动 B4-W。"""

from __future__ import annotations

import sys

from run_five_layer_b4w import main


if __name__ == "__main__":
    if "--model" in sys.argv:
        raise SystemExit("B6-only 包已固定为 b6_gated_fpn；请不要传入 --model。")
    sys.argv[1:1] = ["--model", "b6_gated_fpn"]
    main()

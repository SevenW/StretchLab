# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StretchLab contributors
import sys

TOOLS = ("compare", "starnet")

if len(sys.argv) > 1 and sys.argv[1] in TOOLS:
    # command-line tools:  python -m stretchlab compare|starnet ...
    import importlib
    sys.exit(importlib.import_module(f"stretchlab.{sys.argv[1]}").main(sys.argv[2:]))

from .ui.mainwindow import main  # noqa: E402

sys.exit(main())

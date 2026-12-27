# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import sounddevice as sd
import typer


def main() -> None:
    default_input, default_output = sd.default.device
    print(f"Default input device: {default_input}")
    print(f"Default output device: {default_output}")
    print()

    devices = sd.query_devices()
    for index, device in enumerate(devices):
        name = device.get("name", "unknown")
        input_channels = device.get("max_input_channels", 0)
        output_channels = device.get("max_output_channels", 0)
        print(
            f"[{index}] {name} "
            f"input_channels={input_channels} "
            f"output_channels={output_channels}"
        )


if __name__ == "__main__":
    typer.run(main)

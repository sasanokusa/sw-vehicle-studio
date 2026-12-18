# Stormworks Vehicle Studio (SWVS) External Telemetry Logger Launcher
# Installs/updates the `swstudio_calibrator` Stormworks addon and starts the live HTTP logger on port 28561.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -m swstudio logger --install-addon --port 28561

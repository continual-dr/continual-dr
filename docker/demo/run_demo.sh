#!/bin/bash
# Starts a virtual display (the authors recommend the windowed simulator) and evaluates policies.
set -euo pipefail
cd /home/continual-dr
HOME="$(mktemp -d)"
export HOME
exec xvfb-run -a -s "-screen 0 1280x720x24" python3 docker/demo/evaluate_policies.py "$@"

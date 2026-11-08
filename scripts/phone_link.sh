#!/usr/bin/env bash
# Keep every USB-connected phone's http://localhost:8000 pointing at this laptop,
# and put the link back automatically whenever a phone reconnects. Works with
# one phone or several (each is addressed by its serial).
#
# Usage: scripts/phone_link.sh [port]      (leave it running; Ctrl+C to stop)
PORT="${1:-8000}"

while true; do
  for serial in $(adb devices | awk 'NR > 1 && $2 == "device" {print $1}'); do
    if ! adb -s "$serial" reverse --list 2>/dev/null | grep -q "tcp:$PORT"; then
      adb -s "$serial" reverse "tcp:$PORT" "tcp:$PORT" >/dev/null 2>&1 \
        && echo "$(date +%T) phone $serial linked: http://localhost:$PORT"
    fi
  done
  sleep 2
done

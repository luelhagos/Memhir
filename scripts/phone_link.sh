#!/usr/bin/env bash
# Keep the phone's http://localhost:8000 pointing at this laptop over USB,
# and put the link back automatically whenever the phone reconnects.
#
# Usage: scripts/phone_link.sh [port]      (leave it running; Ctrl+C to stop)
PORT="${1:-8000}"

while true; do
  adb wait-for-usb-device
  if ! adb reverse --list | grep -q "tcp:$PORT"; then
    adb reverse "tcp:$PORT" "tcp:$PORT" >/dev/null \
      && echo "$(date +%T) phone linked: http://localhost:$PORT"
  fi
  sleep 2
done

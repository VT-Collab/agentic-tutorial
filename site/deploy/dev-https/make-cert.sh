#!/usr/bin/env bash
# Self-signed certificate for the dev HTTPS proxy, valid for localhost and this machine's current addresses.
# Rerun after switching networks if you want the addresses listed (browsers warn either way).
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)/certs"
mkdir -p "$dir"
san="DNS:localhost,IP:127.0.0.1"
for ip in $(hostname -I 2>/dev/null); do [[ $ip == *.* ]] && san="$san,IP:$ip"; done
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=agentic-policies dev" \
  -addext "subjectAltName=$san" -keyout "$dir/dev.key" -out "$dir/dev.crt" 2>/dev/null
chmod 600 "$dir/dev.key"
echo "wrote $dir/dev.crt for $san"

#!/bin/bash
# Temporary public HTTPS address for the demo (Cloudflare quick tunnel; the URL
# is printed in the log and changes on every start). Phones need HTTPS for the camera.
exec cloudflared tunnel --no-autoupdate --config /dev/null --url http://127.0.0.1:${PORT:-8200}

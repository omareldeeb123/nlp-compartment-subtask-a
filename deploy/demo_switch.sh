#!/bin/sh
# Switch the model of the deployed service off or on (failure test for the live demo).
# Usage: ./deploy/demo_switch.sh off|on      The token is read from deploy/.env.local.
DIR=$(cd "$(dirname "$0")" && pwd)
. "$DIR/.env.local"
HOST=${HOST:-https://literallens.vercel.app}
case "$1" in
  off) BODY='{"enabled": false, "minutes": 5}' ;;
  on)  BODY='{"enabled": true}' ;;
  *)   echo "usage: $0 off|on"; exit 1 ;;
esac
curl -s -X POST "$HOST/api/admin/model" -H "content-type: application/json" -H "x-admin-token: $ADMIN_TOKEN" -d "$BODY"
echo
sleep 3
curl -s "$HOST/api/health"
echo

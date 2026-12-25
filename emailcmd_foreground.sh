#!/bin/bash
# launchd entrypoint for the BetIQ email command poller (com.betiq.emailcmd). Separate process from the API server.
cd "$(dirname "$0")/backend" || exit 1
exec /Users/joseportillo/anaconda3/envs/betiq/bin/python -u -m email_cmd.daemon

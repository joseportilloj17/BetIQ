"""BetIQ email command channel — inbound IMAP poller (separate launchd process) + whitelisted commands.

Security model (see config.py / auth.py):
  sender auth  — Gmail authenticated-submission (self-sent, \\Sent label) OR external dkim/dmarc pass for an
                 allow-listed address;  AND
  token        — READ token (Tier 1 only) or WRITE token (Tier 2/3, also required on the confirmation reply).
The daemon never opens bets.db / historical.db for writing: mutations go through the API server.
"""

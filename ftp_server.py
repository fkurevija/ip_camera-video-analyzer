#!/usr/bin/env python3
"""Reolink FTPS server - runs on Windows, serves D:\Reolink via FTPS (explicit TLS).

Usage: python ftp_server.py
"""

import os
import sys
import logging
from pyftpdlib.authorizers import DummyAuthorizer
from pyftpdlib.handlers.ftps.control import TLS_FTPHandler
from pyftpdlib.servers import FTPServer

# --- Configuration ---
FTP_PORT = 2121
FTP_HOST = "0.0.0.0"  # Listen on all interfaces
FTP_USER = "reolink"
FTP_PASS = "CHANGE_ME"  # Set a secure password
REOLINK_DIR = r"D:\Reolink"
LOGS_DIR = os.path.join(REOLINK_DIR, "logs")
CERT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ftps.crt")
KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ftps.key")

# --- Create required directories ---
for d in (REOLINK_DIR, LOGS_DIR):
    os.makedirs(d, exist_ok=True)

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOGS_DIR, "ftps_server.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("reolink-ftps")

# --- Authorizer ---
authorizer = DummyAuthorizer()
authorizer.add_user(FTP_USER, FTP_PASS, REOLINK_DIR, perm="elradfmwMT")
authorizer.add_anonymous(REOLINK_DIR, perm="elr")  # read-only anonymous

# --- FTPS Handler (explicit TLS) ---
handler = TLS_FTPHandler
handler.authorizer = authorizer
handler.certfile = CERT_FILE
handler.keyfile = KEY_FILE
handler.banner = "Reolink FTPS Server ready"
# Require TLS on control channel; data channel TLS optional for camera compatibility
handler.tls_control_required = True
handler.tls_data_required = False
handler.passive_ports = range(60000, 60010)  # For passive mode behind NAT/firewall

# --- Server ---
server = FTPServer((FTP_HOST, FTP_PORT), handler)
server.max_cons = 256
server.max_cons_per_ip = 5

logger.info("Starting FTPS server on %s:%d -> %s", FTP_HOST, FTP_PORT, REOLINK_DIR)
logger.info("User: %s / Pass: %s", FTP_USER, FTP_PASS)
logger.info("TLS control required: True, TLS data required: False")

try:
    server.serve_forever()
except KeyboardInterrupt:
    logger.info("Shutting down FTPS server")
    server.close_all()
    sys.exit(0)

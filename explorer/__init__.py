"""Interactive explorer for the RNAseqDB factorized diffusion model.

server.py runs next to the model (the T4 VM, inside the ip3g container) and keeps
the real corpus, the synthetic replica and the model loaded; control.py runs on
the laptop, drives the VM and serves the UI in static/. See the "Explorer"
section of CLAUDE.md.
"""

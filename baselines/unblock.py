"""Runs a program with the signal SIGCHLD unblocked: python unblock.py PROGRAM ARGS...

Ours. Some launchers (Slurm's srun among them) start a program with SIGCHLD blocked. The forkserver of
multiprocessing then never learns that a worker ended: ended workers are not replaced and closing a pool waits
forever. Warnings are silenced (-W ignore). It writes nothing. Not needed if your shell does not block the signal.
The paper's runs of LLaMEA and LLaMEA-HPO were started through it."""

import os, signal, sys

signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGCHLD])
os.execv(sys.executable, [sys.executable, "-W", "ignore", *sys.argv[1:]])

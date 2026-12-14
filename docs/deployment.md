# Deployment

Untested on real hardware. Treat this as the intended procedure, not a verified one.

Assumed machine: one GPU, Ubuntu 24.04, a recent NVIDIA driver, a login user with sudo, and a serving stack that offers an OpenAI-compatible endpoint (the default config uses vLLM).

1. **Copy the code:** `deploy/push.sh HOST` (an ssh alias) puts it under `/srv/sci/code`.
2. **Set up users, folders and network rules:** `sudo bash security/setup_machine.sh --engineer $USER`. Add `--dry-run` first to read what it would do.
3. **Check the isolation:** `bash security/check_isolation.sh`. Every line must say PASS.
4. **Put model weights** under `/srv/sci/models` and adjust `serve_cmd`, `server_awake_gb` and `gpu_frac` in `config/gpu.json` to what you measure.
5. **Create the stores:** `python -m scientist.init_store --store /srv/sci/public --agenda your_agenda.json` as the online loop user, and the same with `--prefix P` for `/srv/sci/protected` as the protected loop user.
6. **Start a phase:** `deploy/run_phase.sh online` or `deploy/run_phase.sh protected`. This switches the server and starts the loop for that phase.
7. **Start priority jobs through the launcher:** `python -m gpu.launch --budget-gb N --name NAME -- <command>`.
8. **Pull the memory back** to your own machine while it runs: `deploy/pull.sh HOST` with `SCI_PUBLIC_DEST`, `SCI_PROTECTED_DEST` and `SCI_PULL_LOG` set.

Measure before trusting any default: model load time, memory when ready and under a long prompt, the time a stop and restart takes, and how much a priority job slows down while the model shares the card.

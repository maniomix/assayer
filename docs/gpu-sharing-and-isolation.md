# Sharing one GPU, and keeping data away from the internet

Everything on this page is implemented and tested against a simulated `nvidia-smi` and a dummy server. None of it has run on a GPU yet. Memory figures in `config/gpu.json` are provisional until measured.

## Two workloads on one card

- **Priority jobs** (training runs) must never be slowed much or run out of memory.
- **The research model** should use what is left, all the time.

### Rules

1. 8 GB of GPU memory always stays free.
2. A priority job declares a memory budget (its measured peak times 1.25, plus 1 GB) and starts only through the launcher: `python -m gpu.launch --budget-gb 60 --name train1 -- python train.py`.
3. The launcher adds up free memory minus what is still promised to running jobs. If the new job does not fit, it stops the research server, waits for the memory to come back, and then starts the job.
4. The server is restarted when free memory covers its footprint, the 8 GB floor and what is still promised to running jobs.
5. While any priority job runs, the research model may generate for only a share of the time (10% to start with): after a request that took `d` seconds the client sleeps `d * (1/share - 1)`.
6. The launcher records each job's peak memory, so budgets can be corrected from measurements.

### What was considered and left out

These are our reading of the vendor documentation in December 2026, not measurements.

- **Hardware partitioning (MIG)** fixes the split of both memory and compute in advance, which is the opposite of using what is left.
- **MPS** needs both workloads under one Unix user and lets a fault in one process affect the others, which conflicts with the isolation below.
- **Moving the model's weights to host RAM while a job runs** (sleep mode in the serving software) would make restarts much faster, but waking has no free-memory check and field reports describe a server left half-awake after an out-of-memory error. The prototype uses plain stop and restart; sleep mode is a candidate once restart times are measured.

Plain time-slicing between processes has no priorities, which is why rule 5 exists.

## Two phases that never meet

| | Online phase | Protected phase |
|---|---|---|
| Purpose | Search and read papers, propose from the literature | Work with protected data and reports derived from it |
| Loop user | `sci_online` | `sci_protected` |
| Server user | `srv_online` | `srv_protected` |
| Network | Loopback, DNS and HTTPS for the loop user; loopback only for the server | Loopback only for both |
| Public store | Read and write | Read only |
| Protected store and data | No access | Read and write |
| Home and cache folders | Own, mode 700 | Own, mode 700 |

No server process ever serves both phases. A phase switch:

1. stops the loop and the model server;
2. waits until no process of a server user is left on the GPU;
3. overwrites free GPU memory;
4. checks the driver version against a configured minimum;
5. starts a fresh server under the other phase's user.

The loop has its own guards on top of the operating-system rules. In the protected phase it refuses to start if an outbound connection succeeds, and the literature-search module is never imported. In the online phase it refuses to start if a protected path is readable. A hypothesis card written in the protected phase has to pass a screen before it is queued: short free-text fields, no long digit runs, no file paths, no long quoted passages.

### Limits of this scheme

- The screen is rule-based. It reduces the chance that data-derived text leaves the protected phase; it does not prove it.
- Overwriting free memory does not cover memory held by running priority jobs.
- The setup and self-check scripts (`security/`) have only been syntax-checked. They have to be run and read on the target machine before anything is trusted.

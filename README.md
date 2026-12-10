# Blackhole p150: why are DRAM reads on NOC1 capped at ~343 GB/s?

On a p150b, bulk DRAM → L1 reads reach the full DRAM bandwidth on NOC0 but never more than two thirds of it on
NOC1, whatever we try.

| reads, DRAM → L1 (GB/s) | NOC0 | NOC1 |
|---|---|---|
| 8 cores, one per bank, best config (3 × 16 KB in flight) | **512** | **343** |
| all 104 workers, each on its own bank | 485–503 | 260–318 |

512 GB/s is the theoretical peak (8 banks × 16 Gbps GDDR6).

What we ruled out:

- **The RISC.** BRISC and NCRISC give identical numbers on the same NoC (the kernel's NoC and RISC are set
  independently).
- **Core placement.** NOC1 stays at ~343 even with the cores that
  `get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)` picks, and with every worker busy.
- **Requests in flight / API.** 1 or 3 × 16 KB in flight, plain `noc_async_read` or the transaction-id variants:
  NOC1 tops out at ~343 in every case.
- **The board.** A second p150b reproduces it to within 0.5 %.

Writes do not have this asymmetry: NOC1 writes reach 512 GB/s from NOC1-adjacent cores.

**Question:** where does the NOC1 read ceiling come from, and is it expected? Is there a configuration
(VC, ordering, packet size, NIU setting) that lets NOC1 reads reach full DRAM bandwidth?

## Run

    python3 dram_bw.py            # the full matrix, 1 s per cell (~3 min)

One ttnn host script (`dram_bw.py`) and one dataflow kernel (`dram_bw.cpp`), public tt-metal / ttnn API only.
Each core moves 16 KB transfers between its slice of one DRAM bank and its L1 for a fixed time; GB/s is timed on
the device and on the host (they agree to 0.1 %).

Environment: p150b, firmware bundle 19.17.1.0, TT-KMD 2.11.0, ttnn / tt-metal 0.83.0, AICLK 1350 MHz under load.

The full matrix (reads and writes × NoC × RISC × placement × depth × API) and a 10 s concurrent read+write stress
test (no hang) are in [RESULTS.md](RESULTS.md).

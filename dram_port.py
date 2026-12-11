"""Blackhole DRAM read bandwidth per GDDR endpoint (subchannel tile) x NoC (ttnn generic_op + dram_port.cpp).

    python3 dram_port.py [safe|mrisc] [seconds_per_cell=0.25]

Each GDDR channel has 3 NoC endpoint tiles (translated x 17 for channels 0-3 / 18 for 4-7, y 12 + 3 * (ch % 4) +
sub). tt-metal's soc descriptor names one per NoC (dram_views worker_endpoint, legacy or SYS-4948 relocated
assignment); the NOC0 one is the port MRISC / CMFW uses for DRAM telemetry. This script:
  1. prints the assignment the device loaded (both NoCs' bank tables, as get_noc_addr_from_bank_id resolves them);
  2. probes every (NoC, endpoint) pair with 4-page reads at two offsets and identifies whose data comes back;
  3. times trid-depth-3 16 KB reads through every pair that returns the right bank's data: 8 cores (1 per bank),
     all workers (13 per bank), and channel 0 alone (1 and 13 cores).
`safe` skips NOC1 through the MRISC port (the SYS-1419 collision class: NOC1 traffic on the NOC0 endpoint);
`mrisc` runs only those pairs (run it last, on its own).
"""
import json, os, statistics, subprocess, sys, time
import torch, ttnn

WHICH = sys.argv[1] if len(sys.argv) > 1 else "safe"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
BANKS, PAGE, PPB = 8, 16384, 512
W = PAGE // 4
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dram_port.cpp")


def telemetry(tag):
    try:
        out = subprocess.run(["tt-smi", "-s"], capture_output=True, text=True, timeout=60).stdout
        t = json.loads(out[out.index("{"):])["device_info"][0]["telemetry"]
        print(f"TELEMETRY {tag} " + json.dumps(t), flush=True)
        return t
    except Exception as e:
        print(f"TELEMETRY {tag} failed: {e!r}", flush=True)


tele0 = telemetry("before")
aiclk = 1350.0  # AICLK under load in every NOCREPRO cell (idle reads 800); checked per cell as cycles / host wall
d = ttnn.open_device(device_id=0)
grid = d.compute_with_storage_grid_size()
maps = [[(c.x, c.y) for c in d.get_optimal_dram_bank_to_logical_worker_assignment(n)]
        for n in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)]

idx = torch.arange(PPB * BANKS * W, dtype=torch.int64).view(PPB, BANKS * W)
host = ((idx * 2654435761) & 0x7FFFFFFF).to(torch.int32)
mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(
    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))}), [PPB, W],
    ttnn.ShardOrientation.ROW_MAJOR))
buf = ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=d, memory_config=mc)
full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
stats = ttnn.from_torch(torch.zeros(grid.x * grid.y, 32, dtype=torch.int32), dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT, device=d, memory_config=ttnn.MemoryConfig(
                            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(full, [1, 32], ttnn.ShardOrientation.ROW_MAJOR)))


def xor_pages(b, p0):  # expected XOR of every word of pages p0..p0+3 of bank b
    import numpy as np
    return int(np.bitwise_xor.reduce(host[p0:p0 + 4, b * W:(b + 1) * W].reshape(-1).numpy().view(np.uint32)))


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def launch(jobs, noc, mode, cycles):
    """jobs: [(core, bank, first, count, ep)], one kernel on BRISC/NOC0 or NCRISC/NOC1 (RISC is irrelevant: NOCREPRO)."""
    args = ttnn.RuntimeArgs()
    for (x, y), b, first, count, ep in jobs:
        args[x][y] = [buf.buffer_address(), b, first, count, cycles & 0xFFFFFFFF, cycles >> 32, stats.buffer_address(),
                      ep[0] if ep else 0, ep[1] if ep else 0]
    cores = [c for c, *_ in jobs]
    k = ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=crs(cores), compile_time_args=[mode, 3], runtime_args=args,
                              config=ttnn.DataMovementConfigDescriptor(
                                  processor=[ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1][noc],
                                  noc=[ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][noc]))
    cb = ttnn.CBDescriptor(total_size=4 * PAGE, core_ranges=crs(sorted(cores)), format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=PAGE)])
    ttnn.synchronize_device(d)
    t0 = time.time()
    ttnn.generic_op([buf, stats], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    ttnn.synchronize_device(d)
    t1 = time.time()
    st = ttnn.to_torch(stats).view(torch.int32).long() & 0xFFFFFFFF
    return [st[y * grid.x + x] for x, y in cores], t1 - t0


def xy(v):
    return (v & 0x3F, (v >> 6) & 0x3F)


# 1. the loaded assignment
row, _ = launch([(maps[0][0], 0, 0, PPB, None)], 0, 1, 0)
if os.environ.get("DRAM_PORT_CC"):  # compile check (ttsim, TT_METAL_KERNELS_EARLY_RETURN=1): both modes, both NoCs
    for noc in (0, 1):
        launch([(maps[noc][0], 0, 0, PPB, (17, 12))], noc, 1, 0)
        launch([(maps[noc][0], 0, 0, PPB, (17, 12))], noc, 0, 1000)
    print("CC OK", flush=True)
    sys.exit(0)
tables = [[xy(int(row[0][2 + 2 * b + n])) for b in range(BANKS)] for n in (0, 1)]
eps = [[(17 + b // 4, 12 + 3 * (b % 4) + s) for s in range(3)] for b in range(BANKS)]
sub_of = lambda b, e: eps[b].index(e)
assign = [[sub_of(b, tables[n][b]) for n in (0, 1)] for b in range(BANKS)]
LEGACY = [[2, 1], [0, 1], [0, 1], [0, 1], [2, 1], [2, 1], [2, 1], [2, 1]]
RELOC = [[0, 2], [1, 2], [1, 2], [1, 2], [2, 0], [2, 0], [2, 0], [2, 0]]
name = "relocated (SYS-4948)" if assign == RELOC else "legacy (pre-relocation)" if assign == LEGACY else "UNKNOWN"
print(f"ASSIGN {name}: per channel [noc0 sub, noc1 sub] = {assign}; NOC0 table {tables[0]}; NOC1 table {tables[1]}", flush=True)
# role of each subchannel tile per channel: "n0" = NOC0 endpoint (= MRISC port), "n1" = NOC1 endpoint, "free"
role = lambda b, s: "n0" if s == assign[b][0] else "n1" if s == assign[b][1] else "free"
ROLES = ("n0", "n1", "free")
ep_of = lambda b, r: next(eps[b][s] for s in range(3) if role(b, s) == r)
allowed = lambda noc, r: ((r == f"n{noc}") if WHICH == "subsets" else (noc == 1 and r == "n1") if WHICH == "rows" else (noc == 1 and r == "n0") == (WHICH == "mrisc"))

# 2. integrity probe, one core per bank (the reading NoC's map), one launch per (NoC, role)
ok = {}
for noc in (0, 1):
    for r in ROLES:
        if not allowed(noc, r):
            continue
        rows, _ = launch([(maps[noc][b], b, 0, PPB, ep_of(b, r)) for b in range(BANKS)], noc, 1, 0)
        res = []
        for b in range(BANKS):
            got = [int(rows[b][g]) for g in (0, 1)]
            who = [[bb for bb in range(BANKS) if xor_pages(bb, g * 256) == got[g]] for g in (0, 1)]
            res.append(who)
        ok[noc, r] = all(res[b][0] == [b] and res[b][1] == [b] for b in range(BANKS))
        print(f"PROBE NOC{noc} {r:4s} endpoints {[ep_of(b, r) for b in range(BANKS)]}: data of banks "
              f"{[w[0] or None for w in res]} -> {'OK' if ok[noc, r] else 'NOT THIS BANK'}", flush=True)


def affine(near):  # all workers, 13 per bank, nearest-first around the bank's map core (as dram_bw.py)
    free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in near]
    groups = [[c] for c in near]
    for _ in range(len(free) // BANKS):
        for b, c in enumerate(near):
            p = min(free, key=lambda q: abs(q[0] - c[0]) + abs(q[1] - c[1])); free.remove(p); groups[b].append(p)
    return groups


# Physical row of each endpoint tile (the yaml's dram: array, NOC0 coordinates; the same for x 0 and x 9), and the
# workers by translated coordinate (Tensix rows are translated == physical, y 2..11; harvesting remaps columns only).
PHYS_ROW = [[0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6]]
tr = {}
for ly in range(grid.y):
    for lx in range(grid.x):
        c = d.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
        tr[c.x, c.y] = (lx, ly)
# Translated -> physical worker column on both p150s (on our two p150s: physical columns 7 and 10 harvested, 16 = dispatch; edit T2P for a different harvest).
T2P = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 11, 10: 12, 11: 13, 12: 14, 13: 15}
assert {x for x, _ in tr} == set(T2P), sorted({x for x, _ in tr})


def row_readers(b, sub, k):
    """k readers for channel b in the row its endpoint's NOC1 response enters first: the endpoint's own row when it is
    a Tensix row, else row 11 (row 1 -> 0 -> 11 going up). NOC1 flows left (-x, wrapping), so channels 0-3 (physical
    x 0) take the physically rightmost columns (15, 14, ...: one wrap hop left of 0) and channels 4-7 (x 9) the columns
    just left of 9 (6, 5, ...). Same-row pairs (b, b + 4) then use disjoint row links."""
    row = PHYS_ROW[b % 4][sub]
    row = row if 2 <= row <= 11 else 11
    cols = sorted((t for t in T2P if (T2P[t] > 9) == (b < 4)), key=lambda t: -T2P[t])
    return [tr[x, row] for x in cols[:k]]


if WHICH == "rows":
    inv = {v: k for k, v in tr.items()}
    print(f"MAP0 translated {[inv[c] for c in maps[0]]}; MAP1 translated {[inv[c] for c in maps[1]]}", flush=True)
    for b in range(BANKS):
        print(f"ROWS bank {b} noc1 sub {assign[b][1]} row {PHYS_ROW[b % 4][assign[b][1]]}: readers (logical) "
              f"{row_readers(b, assign[b][1], 4)}", flush=True)

# 3. bandwidth
cyc = int(SECONDS * aiclk * 1e6)
print(f"{'NoC':4s} {'port':5s} {'cores':12s} {'GB/s':>7s} {'GB/s/ch':>8s} {'B/cyc/ch':>8s} {'host GB/s':>9s} {'cyc/wall':>8s}", flush=True)
for noc in (0, 1):
    for r in ROLES:
        if not ok.get((noc, r)):
            continue
        groups = affine(maps[noc])
        if WHICH == "subsets":  # which channels share the cap: 1 reader per channel, channel subsets
            sets = {"ch " + "".join(map(str, chs)): [(b, [groups[b][0]]) for b in chs] for chs in
                    ([0], [0, 1], [0, 2], [0, 1, 2], [0, 1, 2, 3], [4, 5, 6, 7], [0, 4], [0, 1, 4, 5], [0, 1, 2, 4, 5, 6],
                     list(range(8)))}
        elif WHICH == "rows":  # NOC1 responses go up (-y) first, then left (-x): readers in the endpoint's own row
            sets = {"map 1/bank": [(b, [maps[noc][b]]) for b in range(BANKS)]}
            for k in (1, 2, 3, 5):
                sets[f"row {k}/bank"] = [(b, row_readers(b, assign[b][noc], k)) for b in range(BANKS)]
            sets["row 1 ch0"] = [(0, row_readers(0, assign[0][noc], 1))]
        else:
            sets = {"8 (1/bank)": [[g[0]] for g in groups], f"{sum(map(len, groups))} (13/bank)": groups,
                    "ch0 x1": [groups[0][:1]], "ch0 x13": [groups[0]]}
            sets = {k: list(enumerate(v)) for k, v in sets.items()}
        for sname, grp in sets.items():
            jobs = []
            for b, cores in grp:
                n = PPB // len(cores)
                jobs += [(c, b, i * n, n, ep_of(b, r)) for i, c in enumerate(cores)]
            launch(jobs, noc, 0, 1000)  # compile + warm
            rows, wall = launch(jobs, noc, 0, cyc)
            dts = [int(rw[0] | (rw[1] << 32)) for rw in rows]
            med = statistics.median(dts)
            nbytes = sum(int(rw[2]) for rw in rows) * PAGE
            gbs = nbytes / (med / (aiclk * 1e6)) / 1e9
            nch = len(grp)
            print(f"BW NOC{noc} {r:5s} {sname:12s} {gbs:7.1f} {gbs / nch:8.1f} {gbs / nch * 1e3 / aiclk:8.2f}"
                  f" {nbytes / wall / 1e9:9.1f} {med / wall / 1e6:8.0f}", flush=True)
ttnn.close_device(d)
telemetry("after")

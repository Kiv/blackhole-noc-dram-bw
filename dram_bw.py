"""Blackhole DRAM <-> L1 bandwidth by NoC, by data-movement RISC, by direction (ttnn generic_op + dram_bw.cpp).

    python3 dram_bw.py [seconds_per_cell=1.0]          the bandwidth matrix
    python3 dram_bw.py stress [seconds_per_case=10]    concurrent bulk reads + writes (NOC1 and a NOC0 control)

Each cell: one DRAM buffer width-sharded over the 8 DRAM banks; every participating worker core streams 16 KB
transfers between its own disjoint slice of one bank and its L1, for `seconds` measured by the device timestamp
counter; one kernel per core, on the RISC and NoC under test. Device GB/s = bytes / (median core cycles / AICLK), AICLK
sampled from tt-smi during the cell. Host GB/s = bytes / host wall around the launch (includes dispatch).
"""
import importlib.metadata, json, os, statistics, subprocess, sys, threading, time
import torch, ttnn

STRESS = sys.argv[1:2] == ["stress"]
SECONDS = float(sys.argv[1 + STRESS]) if len(sys.argv) > 1 + STRESS else (10.0 if STRESS else 1.0)
BANKS, PAGE, PAGES_PER_BANK = 8, 16384, 512
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dram_bw.cpp")


def smi():
    out = subprocess.run(["tt-smi", "-s"], capture_output=True, text=True, timeout=60).stdout
    return json.loads(out[out.index("{"):])


clk = []  # (time, AICLK MHz), sampled in the background for the whole run
stop = threading.Event()
def sampler():
    while not stop.is_set():
        try: clk.append((time.time(), float(smi()["device_info"][0]["telemetry"]["aiclk"])))
        except Exception: time.sleep(0.5)

info = smi()
dev0 = info["device_info"][0]
def ver(p):
    try: return importlib.metadata.version(p)
    except Exception: return "?"
print("ttnn", ver("ttnn"), "| tt-smi", subprocess.run(["tt-smi", "--version"], capture_output=True, text=True).stdout.strip(), "| python", sys.version.split()[0])
print("host", json.dumps(info.get("host_info", {})))
print("board", json.dumps(dev0.get("board_info", {})))
print("firmwares", json.dumps(dev0.get("firmwares", {})))

d = ttnn.open_device(device_id=0)
grid = d.compute_with_storage_grid_size()
maps = [[(c.x, c.y) for c in d.get_optimal_dram_bank_to_logical_worker_assignment(n)] for n in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)]
print(f"worker grid {grid.x}x{grid.y}; bank-adjacent workers per bank: NOC_0 map {maps[0]}, NOC_1 map {maps[1]}")


def affine(near):  # all workers, bank-affine: equal share per bank, nearest-first around its bank-adjacent worker
    free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in near]
    groups = [[c] for c in near]
    for _ in range(len(free) // BANKS):
        for b, c in enumerate(near):
            p = min(free, key=lambda q: abs(q[0] - c[0]) + abs(q[1] - c[1])); free.remove(p); groups[b].append(p)
    return groups


# name -> (per-bank core groups, interleave). "map0/map1" = placement from the NOC_0 / NOC_1 bank->worker map.
N = len(affine(maps[0])[0]) * BANKS
SETS = {"8 map0": ([[c] for c in maps[0]], 0), "8 map1": ([[c] for c in maps[1]], 0),
        f"{N} map0": (affine(maps[0]), 0), f"{N} map1": (affine(maps[1]), 0), f"{N} intlv": (affine(maps[0]), 1)}
vc = [b & 3 for b in range(BANKS)]  # read VC per bank (requests from one bank's readers share a VC)

dram_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(
    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))}),
    [PAGES_PER_BANK, PAGE // 4], ttnn.ShardOrientation.ROW_MAJOR))
buf = ttnn.from_torch(torch.zeros(PAGES_PER_BANK, BANKS * PAGE // 4, dtype=torch.int32), dtype=ttnn.uint32,
                      layout=ttnn.ROW_MAJOR_LAYOUT, device=d, memory_config=dram_mc)
full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
stats = ttnn.from_torch(torch.zeros(grid.x * grid.y, 16, dtype=torch.int32), dtype=ttnn.uint32,
                        layout=ttnn.ROW_MAJOR_LAYOUT, device=d, memory_config=ttnn.MemoryConfig(
                            ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(full, [1, 16], ttnn.ShardOrientation.ROW_MAJOR)))


def run(jobs, depth, trid, cycles):
    """jobs: [(risc 0|1, noc 0|1, WRITE 0|1|2, (groups, interleave), op(core index) for WRITE 2)], one kernel each."""
    kernels, rows, union = [], [], set()
    for risc, noc, write, (groups, inter), op in jobs:
        args, flat = ttnn.RuntimeArgs(), []
        for b, grp in enumerate(groups):
            n = PAGES_PER_BANK // len(grp)
            for i, (x, y) in enumerate(grp):
                args[x][y] = [buf.buffer_address(), b, i * n, n, cycles & 0xFFFFFFFF, vc[b], stats.buffer_address() + 32 * risc,
                              inter, op(len(flat)), cycles >> 32]
                flat.append((x, y))
                rows.append((y * grid.x + x, 8 * risc))
        union |= set(flat)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=crs(flat), compile_time_args=[write, depth, trid], runtime_args=args,
            config=ttnn.DataMovementConfigDescriptor(
                processor=[ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1][risc],
                noc=[ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][noc])))
    cb = ttnn.CBDescriptor(total_size=4 * PAGE, core_ranges=crs(sorted(union)), format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=PAGE)])
    ttnn.synchronize_device(d)
    t0 = time.time()
    ttnn.generic_op([buf, stats], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb]))
    ttnn.synchronize_device(d)
    t1 = time.time()
    st = ttnn.to_torch(stats).view(torch.int32).long() & 0xFFFFFFFF
    dts = [int(st[r, o] | (st[r, o + 1] << 32)) for r, o in rows]
    med = statistics.median(dts)  # every core runs for the same duration; a core's timer is an outlier if off by > 5 %
    odd = [dt for dt in dts if abs(dt - med) > 0.05 * med]
    return sum(int(st[r, o + 2]) for r, o in rows) * PAGE, med, t0, t1, odd


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def measure(jobs, depth, trid, seconds):
    run(jobs, depth, trid, 1000)  # compile + warm
    nbytes, cyc, t0, t1, odd = run(jobs, depth, trid, int(seconds * max(c for _, c in clk) * 1e6))
    during = [c for t, c in clk if t0 <= t <= t1] or [clk[-1][1]]
    f = statistics.median(during) * 1e6
    return dict(dev=nbytes / (cyc / f) / 1e9, host=nbytes / (t1 - t0) / 1e9, aiclk=f / 1e6,
                aiclk_range=(min(during), max(during)), secs=cyc / f, odd_core_cycles=odd, cyc_per_wall_mhz=cyc / (t1 - t0) / 1e6)


threading.Thread(target=sampler, daemon=True).start()
time.sleep(3)
run([(0, 0, 0, SETS["8 map0"], lambda j: 0)], 3, 1, 2_000_000_000)  # ~1.5 s of load: the sampler sees the loaded AICLK
res = []
HDR = f"{'dev GB/s':>8s} {'host GB/s':>9s} {'AICLK':>5s} {'cyc/wall':>8s} {'s':>5s}"
row = lambda r: (f"{r['dev']:8.1f} {r['host']:9.1f} {r['aiclk']:5.0f} {r['cyc_per_wall_mhz']:8.0f} {r['secs']:5.2f}"
                 + (f"  timer outliers {r['odd_core_cycles']}" if r['odd_core_cycles'] else ""))
if STRESS:  # concurrent bulk DRAM reads and writes, all workers, banks interleaved, plain API, 2 reads + 2 writes
    ALL = SETS[f"{N} intlv"]
    CASES = {"NOC0 control: alternate cores read / write": [(0, 0, 2, ALL, lambda j: j & 1)],
             "NOC1 reads + NOC0 writes, same core (BRISC reads, NCRISC writes)":
                 [(0, 1, 0, ALL, lambda j: 0), (1, 0, 1, ALL, lambda j: 0)],
             "NOC1: alternate cores read / write": [(0, 1, 2, ALL, lambda j: j & 1)],
             "NOC1: every core alternates read / write": [(0, 1, 2, ALL, lambda j: 2)]}
    print(f"{'stress case':70s} {HDR}")
    for name, jobs in CASES.items():
        print(f"{name:70s} ...", flush=True)
        r = dict(case=name, **measure(jobs, 4, 0, SECONDS)); res.append(r)
        print(f"{name:70s} {row(r)}", flush=True)
else:
    print(f"{'dir':5s} {'NoC':>3s} {'RISC':6s} {'cores':>9s} {'depth':>5s} {'api':5s} {HDR}")
    for write in (0, 1):
        for cores in SETS:
            for depth, trid in ((1, 0), (3, 0), (1, 1), (3, 1)):
                for noc in (0, 1):
                    for risc in (0, 1):
                        r = dict(dir="write" if write else "read", noc=noc, risc=["BRISC", "NCRISC"][risc],
                                 cores=cores, depth=depth, api="trid" if trid else "plain",
                                 **measure([(risc, noc, write, SETS[cores], lambda j: 0)], depth, trid, SECONDS))
                        res.append(r)
                        print(f"{r['dir']:5s} {noc:3d} {r['risc']:6s} {cores:>9s} {depth:5d} {r['api']:5s} {row(r)}",
                              flush=True)
stop.set()
json.dump(dict(results=res, smi=info), open(os.environ.get("NOCREPRO_OUT", "dram_bw_results.json"), "w"), indent=1)
ttnn.close_device(d)

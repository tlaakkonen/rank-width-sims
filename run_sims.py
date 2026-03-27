import subprocess
import pickle
import tqdm

def run_in_parallel(*args):
    handles = []
    for arg in args:
        handles.append(subprocess.Popen(arg, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))

    outputs = []
    for handle in handles:
        handle.wait()
        outputs.append(handle.stdout.read())

    return outputs

total = []
for q in tqdm.tqdm([16, 24, 32, 40], dynamic_ncols=True):
    for g in tqdm.tqdm([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], position=1, leave=False, dynamic_ncols=True):
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "cliffordt", str(q), str(g), "0.2"]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total.append((q, g, data))
        pickle.dump(total, open("cliffordt_data.pkl", "wb"))
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "cliffordt", str(q), str(g), "0.2"]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total[-1][2].extend(data)
        pickle.dump(total, open("cliffordt_data.pkl", "wb"))

total = []
for q in tqdm.tqdm([8, 12, 16, 20, 24, 28, 32], dynamic_ncols=True):
    for dr in tqdm.tqdm([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], position=1, leave=False, dynamic_ncols=True):
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "pauli", str(q), str(int(dr*q)), "2", str(q // 2)]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total.append((q, dr, data))
        pickle.dump(total, open("pauli_data.pkl", "wb"))
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "pauli", str(q), str(int(dr*q)), "2", str(q // 2)]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total[-1][2].extend(data)
        pickle.dump(total, open("pauli_data.pkl", "wb"))

total = []
for n in tqdm.tqdm([16, 32, 48, 64], dynamic_ncols=True):
    for p in tqdm.tqdm([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0], position=1, leave=False, dynamic_ncols=True):
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "erdosrenyi", str(n), str(p)]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total.append((n, p, data))
        pickle.dump(total, open("erdosrenyi_data.pkl", "wb"))
        outs = run_in_parallel(*[
            ["target/release/rank-sims", "erdosrenyi", str(n), str(p)]
        ]*16)
        data = [list(map(float, line.strip().split())) for line in outs]
        total[-1][2].extend(data)
        pickle.dump(total, open("erdosrenyi_data.pkl", "wb"))




#!/usr/bin/env python3
"""Map and verify the last two completed refinement rounds with Berkeley ABC."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def unseal(data):
    checksum, sep, body = data.partition(b"\n")
    require(sep and digest(body).encode() == checksum, "checkpoint checksum mismatch")
    return body


def finalists(state, original):
    """Return the saved LUT width and only the rounds bound to this checkpoint."""
    manifest = unseal((state / "finalists").read_bytes()).decode().split()
    source, checkpoint, cover, last = manifest
    final = (state / "final").read_bytes()
    header, progress = unseal(final).splitlines()[:2]
    version, identity, k, *_ = header.decode().split()
    require(version == "LUT4" and identity == source == digest(original)
            and checkpoint == digest(final), "checkpoint or input mismatch")
    require(k in ("4", "5", "6", "7", "8"), "expected checkpoint LUT size from 4 to 8")
    require(progress.split()[3] == b"9" and progress.split()[5].decode() == last,
            "expected a completed optimization")
    last = int(last)
    data = (state / "final.pla").read_bytes()
    require(last >= 0 and digest(data) == cover, "changed final PLA")
    rounds = []
    if last == 0:
        rounds.append((0, data))
    for number in range(max(1, last - 1), last + 1):
        name = f"round-{number}.pla"
        raw = (state / name).read_bytes()
        require(digest(raw) == (state / (name + ".sha256")).read_text().strip()
                and (number != last or raw == data), "changed " + name)
        rounds.append((number, raw))
    return int(k), rounds


def mapping_script(k):
    """Keep the original 40 passes and change only the mapping width."""
    template = Path(__file__).with_name("lut6.abc").read_bytes()
    command = b"&if -m -a -K 6;"
    require(template.count(command) == template.count(b"-K ") == 40,
            "expected the 40-pass LUT6 script")
    if k == 6:
        return template
    return template.replace(command, f"&if -m -a -K {k};".encode("ascii"))


def pla(data, kind):
    headers, rows = {}, []
    for line in data.decode().splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        key, *values = fields
        if key.startswith("."):
            if key in (".e", ".end"):
                break
            headers[key] = values
        else:
            y, = values
            rows.append((key, y))
    n, m = int(headers[".i"][0]), int(headers[".o"][0])
    require(n > 0 and m > 0 and headers[".type"] == [kind], "wrong PLA header")
    require(int(headers.get(".p", [len(rows)])[0]) == len(rows), "wrong PLA product count")
    for x, y in rows:
        require(len(x) == n and len(y) == m and not set(x+y)-set("01-") and
                "-" not in (x if kind == "fr" else y), "invalid PLA row")
    return n, m, headers, rows


class Observations:
    """Each integer carries one bit per original observation, including duplicates."""
    def __init__(self, data):
        self.n, self.m, self.headers, rows = pla(data, "fr")
        require(rows, "empty care table")
        self.mask = (1 << len(rows)) - 1

        def columns(side, symbols):
            for bits in zip(*(row[side] for row in rows)):
                text = "".join(bits)
                yield int(text.translate(str.maketrans("01-", symbols)), 2)

        self.inputs = list(columns(0, "010"))
        self.ones = list(columns(1, "010"))
        self.care = list(columns(1, "110"))
        self.bits = sum(bin(v).count("1") for v in self.care)

    def product(self, pattern, inputs):
        value = self.mask
        for bit, x in zip(pattern, inputs):
            if bit == "0":
                value &= self.mask ^ x
            elif bit == "1":
                value &= x
        return value

    def check(self, values):
        require(len(values) == self.m, "wrong output count")
        for i, (v, y, mask) in enumerate(zip(values, self.ones, self.care)):
            require(not (v ^ y) & mask, f"care mismatch at output {i + 1}")

    def normalize(self, data):
        n, m, headers, rows = pla(data, "f")
        require((n, m) == (self.n, self.m), "cover dimensions changed")
        ports = {}
        for key, count in ((".ilb", n), (".ob", m)):
            labels = headers[key]
            require(len(labels) == count and self.headers.get(key, labels) == labels,
                    "changed port order")
            ports[key] = labels
        values = [0] * m
        lines = [f".i {n}", f".o {m}", ".type f", f".p {len(rows)}"]
        for x, y in sorted(rows):
            bits = self.product(x, self.inputs)
            for i, pin in enumerate(y):
                if pin == "1":
                    values[i] |= bits
            lines.append(x + " " + y)
        self.check(values)
        return ("\n".join(lines) + "\n.e\n").encode(), ports

    def verify(self, network, k):
        gates, table = {}, None
        ins = outs = None
        ended = False
        for line in network.read_text().replace("\\\n", " ").splitlines():
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            key, *args = fields
            require(not ended, "data after BLIF end")
            if key == ".inputs":
                ins = args
            elif key == ".outputs":
                outs = args
            elif key == ".names":
                pins, name = args[:-1], args[-1]
                require(len(pins) <= k, f"driver {name} exceeds LUT{k} input limit")
                require(name not in gates, f"duplicate driver {name}")
                table = []
                gates[name] = pins, table
            elif key == ".end":
                ended = True
            elif key != ".model":
                require(table is not None, "expected BLIF .names")
                pattern, phase = fields if pins else ("", key)
                require(len(pattern) == len(pins) and not set(pattern)-set("01-")
                        and phase in ("0", "1") and (not table or phase == table[0][1]),
                        "invalid BLIF row")
                table.append((pattern, phase))

        def ordered(names, prefix, count):
            return names is not None and len(names) == count and all(
                re.fullmatch(prefix + "0*" + str(i), name) for i, name in enumerate(names))

        require(ended and ordered(ins, "x", self.n) and ordered(outs, "z", self.m)
                and not set(ins).intersection(gates), "unexpected ABC ports")
        values = dict(zip(ins, self.inputs))
        depth = dict.fromkeys(ins, 0)
        uses = defaultdict(list)
        remaining = {}
        for name, (pins, _) in gates.items():
            remaining[name] = len(pins)
            for pin in pins:
                uses[pin].append(name)
        ready = deque(ins + [g for g in gates if not remaining[g]])
        while ready:
            name = ready.popleft()
            if name in gates:
                pins, table = gates[name]
                depth[name] = 1 + max((depth[p] for p in pins), default=-1)
                inputs = [values[p] for p in pins]
                v = 0
                for pattern, _ in table:
                    v |= self.product(pattern, inputs)
                values[name] = self.mask ^ v if table and table[0][1] == "0" else v
            for child in uses[name]:
                remaining[child] -= 1
                if not remaining[child]:
                    ready.append(child)
        require(len(depth) == len(gates) + self.n, "cycle or missing driver")
        self.check([values[name] for name in outs])
        return len(gates), max(depth[name] for name in outs), ins, outs


def evaluate(work, abc, spec, k):
    # Only fixed filenames enter the ABC command language.
    # ABC can leave history and auxiliary files beside its network.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        cmd = "read_pla ../cover.pla; source ../mapping.abc; print_stats; write_blif mapped.blif"
        result = subprocess.run([abc, "-c", cmd], cwd=folder, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                env=dict(os.environ, OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1"))
        log = result.stdout
        (work / "abc.log").write_bytes(log)
        stats = re.findall(rb"\bnd\s*=\s*(\d+).*?\blev\s*=\s*(\d+)", log)
        require(result.returncode == 0 and len(stats) == 1, "ABC failed\n" + log[-500:].decode(errors="replace"))
        net = folder / "mapped.blif"
        nodes, depth, ins, outs = spec.verify(net, k)
        require((nodes, depth) == tuple(map(int, stats[0])), "ABC statistics disagree with BLIF")
        net.rename(work / net.name)
    return dict(nodes=nodes, depth=depth, checked_bits=spec.bits, inputs=ins, outputs=outs,
                network_sha256=digest((work / net.name).read_bytes()))


def rank(row):
    return row["nodes"], row["depth"], -row["round"]


def select(source, state, destination, abc, jobs):
    require(not destination.exists(), "choose a new destination directory")
    program = shutil.which(str(abc))
    require(program, "ABC executable unavailable")
    program = Path(program).resolve()
    original = source.read_bytes()
    spec = Observations(original)
    k, covers = finalists(state, original)
    schedule = mapping_script(k)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        tasks, rounds = {}, []
        for number, raw in covers:
            data, ports = spec.normalize(raw)
            key = digest(data)
            if key not in tasks:
                work = stage / f"round-{number}"
                work.mkdir()
                (work / "cover.pla").write_bytes(data)
                (work / "mapping.abc").write_bytes(schedule)
                tasks[key] = work
            rounds.append(dict(round=number, pla_sha256=key, folder=tasks[key].name))
        with ThreadPoolExecutor(max_workers=jobs) as slots:
            scores = {key: slots.submit(evaluate, work, program, spec, k) for key, work in tasks.items()}
            for row in rounds:
                row.update(scores[row["pla_sha256"]].result())
        winner = min(rounds, key=rank)
        for name in ("cover.pla", "mapped.blif"):
            shutil.copyfile(stage / winner["folder"] / name, stage / name)
        report = dict(selected=winner["round"], lut_size=k, candidates=rounds,
                      source_sha256=digest(original),
                      abc_sha256=digest(program.read_bytes()), script_sha256=digest(schedule),
                      input_labels=ports[".ilb"], output_labels=ports[".ob"])
        (stage / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(destination)
    return dict(winner, lut_size=k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original .type fr point table")
    parser.add_argument("state", type=Path, help="completed .lut-state directory")
    parser.add_argument("destination", type=Path, help="new result directory")
    parser.add_argument("--abc", default="abc", help="ABC executable")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        best = select(args.source, args.state, args.destination, args.abc, args.jobs)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(1, f"selection failed: {error}\n")
    print(f"round {best['round']}, {best['nodes']} LUT{best['lut_size']}s, depth {best['depth']}, "
          f"{best['checked_bits']} verified bits")

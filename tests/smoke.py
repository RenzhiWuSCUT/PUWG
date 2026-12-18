"""Run real GPU simulations with isolated, synthetic inputs. Python 3.9+."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "two-cells"
FIELDS = {"canTempL", "canRHumL", "canWindL", "canLSTL", "COMFAL",
          "EnergyTotalL", "ElecTotalL", "Q_elecCoolingL", "Q_elecHeatingL"}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(exe, directory, day, change_traffic=False):
    directory.mkdir()
    config = json.loads((EXAMPLE / "paths.json").read_text())
    global_csv = directory / "global.csv"
    settings = (EXAMPLE / "global.csv").read_text().replace("day,2", f"day,{day}")
    global_csv.write_text(settings)
    config["Global Parameters Path"] = str(global_csv)
    if change_traffic:
        traffic = directory / "traffic.csv"
        with (EXAMPLE / "traffic.csv").open() as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            row[1] = "0"
        with traffic.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        config["Traffic Config Path"] = str(traffic)
    path = directory / "paths.json"
    path.write_text(json.dumps(config))
    subprocess.run([exe, path], cwd=ROOT, check=True, timeout=180)
    result = directory / "PUWG Output Dir" / f"PUWG Simulation Result_2022010{day}-1.json"
    data = json.loads(result.read_text())
    check(set(data) == FIELDS, "Unexpected output fields")
    for field, hours in data.items():
        check(set(hours) == {str(i) for i in range(1, 25)}, field)
        for pair in hours.values():
            check(len(pair) == 2 and all(isinstance(x, (float, int)) and math.isfinite(x)
                                         for x in pair), f"Invalid output in {field}")
    temps = data["canTempL"]
    check(all(5 < t < 50 for pair in temps.values() for t in pair), "Temperature range")
    return temps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, nargs="?", default=ROOT / "build/Release/puwg.exe")
    exe = parser.parse_args().executable.resolve()
    subprocess.run([exe, "--help"], check=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        baseline = run(exe, root / "baseline", 2)
        modified = run(exe, root / "traffic", 2, True)
        check(all(math.isclose(baseline[h][0], modified[h][0], abs_tol=1e-6)
                  for h in baseline), "Traffic leaked into the other cell")
        check(any(abs(baseline[h][1] - modified[h][1]) > 1e-4 for h in baseline),
              "Second cell did not respond to its own traffic profile")
        run(exe, root / "jan1", 1)
        missing = subprocess.run([exe, root / "missing.json"], cwd=ROOT)
        check(missing.returncode == 1, "Missing configuration should fail")
    print("PASS: 3 GPU runs, 9 fields, 24 hours, 2 cells, traffic isolation and missing input")


if __name__ == "__main__":
    main()

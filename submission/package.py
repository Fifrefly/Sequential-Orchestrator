"""Build a compact local archive of code, report, slides, tables and figures."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package():
    root = Path(__file__).resolve().parents[1]
    specs = ("README.md", "requirements.txt", "requirements-v2.txt", "routing_check.py",
             "configs/base.json", "experiments/*.py", "tests/*.py", "results-v2/*.json",
             "results-v2/RESULTS.md", "results-v2/tables/*.csv", "results-v2/figures/*.pdf",
             "results-v2/figures/*.png", "submission/*.tex", "submission/report.pdf",
             "submission/SI252-slides.pptx", "submission/package.py")
    files = []
    for pattern in specs:
        matches = sorted(root.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        files.extend(matches)
    target = root/"submission"/"SI252-project.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(root).as_posix())
    with ZipFile(target) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise RuntimeError("Invalid archive")
    print(f"{target}: {len(files)} files, {target.stat().st_size/2**20:.2f} MiB")


if __name__ == "__main__":
    package()

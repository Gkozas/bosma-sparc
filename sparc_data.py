"""Download and load the SPARC Rotmod_LTG rotation-curve files."""
import os, io, zipfile, urllib.request
import numpy as np

SPARC_URL = "https://zenodo.org/records/16284118/files/Rotmod_LTG.zip?download=1"
DATA_DIR = os.environ.get("SPARC_DIR", "SPARC_data")

def ensure_data():
    if os.path.isdir(DATA_DIR) and any(f.endswith("_rotmod.dat") for f in os.listdir(DATA_DIR)):
        return DATA_DIR
    print("Downloading SPARC Rotmod_LTG from Zenodo ...")
    buf = urllib.request.urlopen(SPARC_URL).read()
    os.makedirs(DATA_DIR, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        z.extractall(DATA_DIR)
    return DATA_DIR

def load_galaxies(min_points=5):
    """Return list of (name, array) with columns:
    r [kpc], Vobs, errV, Vgas, Vdisk, Vbul [km/s]."""
    d = ensure_data()
    # rotmod files may sit in DATA_DIR or a subfolder
    files = []
    for root, _, fnames in os.walk(d):
        files += [os.path.join(root, f) for f in fnames if f.endswith("_rotmod.dat")]
    gals = []
    for fp in sorted(files):
        rows = []
        for line in open(fp):
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 5:
                continue
            try:
                rows.append(list(map(float, p[:5])) +
                            [float(p[5]) if len(p) > 5 else 0.0])
            except (ValueError, IndexError):
                continue
        if len(rows) >= min_points:
            gals.append((os.path.basename(fp).replace("_rotmod.dat", ""),
                         np.array(rows)))
    print(f"Loaded {len(gals)} galaxies with >= {min_points} points.")
    return gals

def sq(v):
    """Sign-preserving square: negative tabulated velocities denote a net
    outward (centrifugal) contribution and must retain their sign."""
    import numpy as _np
    return v * _np.abs(v)

def vbar2(a, Ud, Ub=None):
    """Baryonic V^2 with disk/bulge mass-to-light ratios (Ub = 1.4 Ud default).
    Components enter with sign-preserving squares (v1.1 fix)."""
    if Ub is None:
        Ub = 1.4 * Ud
    return sq(a[:, 3]) + Ud * sq(a[:, 4]) + Ub * sq(a[:, 5])

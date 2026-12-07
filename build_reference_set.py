#!/usr/bin/env python3
"""
RADPT — build the applicability-domain reference set from ChEMBL
================================================================
Replaces the 77-compound hand-entered seed set in ad.py with approved small
molecules pulled from ChEMBL, standardised, deduplicated, and calibrated.

Run this ONCE on your own machine, commit the two output files, redeploy.

    pip install rdkit
    python build_reference_set.py

Outputs, written next to this script:
    reference_drugs.smi        the set itself — smiles<TAB>name, with a header
    reference_calibration.json the leave-one-out distribution and thresholds

WHY THE CALIBRATION IS PRECOMPUTED — and how much it actually saves
-------------------------------------------------------------------
ad.py derives its thresholds from the leave-one-out nearest-neighbour
similarity distribution inside the reference set, which is O(n^2). At 3,000
compounds that is ~9 million Tanimoto comparisons on every process start.

Measured, not assumed: on a 3,000-compound set that costs about 1.1 s of extra
import time (1.4 s computing versus 0.3 s loading a precomputed file), and peak
RSS is ~60 MB either way. So this is a modest saving, not a rescue — RDKit's
BulkTanimotoSimilarity is far faster than the O(n^2) label suggests.

It is still worth doing, for three reasons that are not about speed: the result
is deterministic so recomputing it on every cold start is pure waste; the JSON
is a dated, inspectable record of how the thresholds were derived; and a
mismatch between the file and the calibration is detectable, which it would not
be if the numbers were only ever in memory.

WHAT THIS SCRIPT DOES NOT DO — and why
--------------------------------------
It does NOT tautomer-normalise or neutralise charges. It only strips salts.
That is deliberate: the query path in app.py fingerprints whatever the user
drew in the editor, with no standardisation at all. Normalising the reference
but not the query would compare differently-processed structures and quietly
bias every similarity. Salt stripping is the one exception, because a
counterion is not part of the drawn molecule and a sodium atom would otherwise
contribute bits to the reference fingerprint that no query can ever match.

If you later add standardisation to the query path, come back and turn on the
same normalisation here. Until then the asymmetry is: reference = largest
fragment only, query = as drawn.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
except ImportError:
    sys.exit("RDKit is not installed. Run:  pip install rdkit")

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"

# Must match ad.py exactly. If these ever diverge, every similarity is wrong.
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
FP_SPEC = "Morgan/ECFP4, radius 2, 2048 bits"

# Organic subset. Platinum complexes, gadolinium contrast agents and technetium
# radiopharmaceuticals are approved drugs, but ECFP4 Tanimoto says nothing useful
# about them and including them would add noise to the LOO distribution.
ALLOWED_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}

# Metals permitted ONLY as a discarded counterion, never in the parent fragment.
#
# The distinction that matters is whether the metal is a spectator or the drug.
# Sodium in diclofenac sodium is a spectator: strip it and diclofenac remains, and
# excluding it would lose every drug that ChEMBL lists only in its salt form.
# Gadolinium in gadopentetate is the drug; lithium in lithium carbonate is the drug;
# platinum in cisplatin is the drug. Strip those and what is left — a DTPA chelator,
# a carbonate, an ammonia — is not the medicine and must not enter the set.
#
# This list is deliberately short. Anything metallic not named here is rejected
# outright, which errs toward dropping a real drug rather than admitting a
# chelating ligand as though it were one.
COUNTERION_METALS = {"Na", "K", "Ca", "Mg"}

# NOT the same as _SMALL_MOL_HEAVY_ATOM_FLOOR (12) in ad.py, and deliberately so.
# That floor is about the QUERY: below 12 heavy atoms an ECFP4 verdict is
# unreliable, so ad.py downgrades such a query to borderline. This floor is about
# REFERENCE MEMBERSHIP, a different question. Paracetamol has 11 heavy atoms and
# metformin 11; a set of "approved drugs" that excludes paracetamol is indefensible,
# and a query of paracetamol finding no exact match in it would be absurd. Small
# drugs are genuinely isolated in ECFP4 space and will drag the percentiles down —
# that is a true property of the chemistry, and the absolute floors in ad.py exist
# to stop it going too far.
#
# 6 excludes only what cannot carry a meaningful ECFP4 fingerprint at all (ethanol,
# urea, simple salts). Upper bound is generous on purpose — the seed set's lack of
# macrolides, glycosides and macrocycles is a known bias this rebuild should remove,
# so erythromycin and cyclosporine are meant to get in.
MIN_HEAVY_ATOMS = 6
MAX_HEAVY_ATOMS = 100


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
def fetch_pages(max_phase: str, page_size: int, cache_dir: str, pause: float) -> list:
    """
    Page through ChEMBL. Each raw page is cached to disk, so a dropped
    connection costs one page rather than the whole download.
    """
    os.makedirs(cache_dir, exist_ok=True)
    molecules, offset, page = [], 0, 0

    while True:
        cache_file = os.path.join(cache_dir, "page_%04d.json" % page)
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            print("  page %-4d (cached)" % page, flush=True)
        else:
            params = {
                "max_phase": max_phase,
                "limit": str(page_size),
                "offset": str(offset),
                "only": "molecule_chembl_id,pref_name,molecule_type,max_phase,molecule_structures",
            }
            url = CHEMBL + "/molecule.json?" + urllib.parse.urlencode(params)
            data = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"Accept": "application/json"})
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception as e:
                    wait = 3 * (attempt + 1)
                    print("  page %-4d attempt %d failed (%s) — retrying in %ds"
                          % (page, attempt + 1, e, wait), flush=True)
                    time.sleep(wait)
            if data is None:
                print("\nGave up on page %d. Re-run the script — cached pages are kept, "
                      "so it resumes from here." % page)
                sys.exit(1)
            with open(cache_file, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            print("  page %-4d fetched" % page, flush=True)
            time.sleep(pause)

        batch = data.get("molecules", [])
        molecules.extend(batch)
        total = (data.get("page_meta") or {}).get("total_count")
        if page == 0 and total:
            print("  ChEMBL reports %s records matching max_phase=%s" % (total, max_phase))
        if len(batch) < page_size:
            break
        offset += page_size
        page += 1
        if page > 200:                      # 200k records: something is wrong
            print("  stopping at 200 pages as a safety limit")
            break

    return molecules


# ---------------------------------------------------------------------------
# standardise + filter
# ---------------------------------------------------------------------------
_LARGEST = rdMolStandardize.LargestFragmentChooser()


def standardise(smiles: str):
    """Salt-strip only. Returns (mol, canonical_smiles) or (None, reason)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "unparseable"
    try:
        mol = _LARGEST.choose(mol)
    except Exception:
        return None, "fragment selection failed"
    if mol is None or mol.GetNumAtoms() == 0:
        return None, "empty after salt strip"
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, "sanitisation failed"
    return mol, Chem.MolToSmiles(mol)


def element_ok(raw_mol) -> tuple[bool, str]:
    """
    Screen the WHOLE record, before salt stripping.

    Checking only after stripping is a trap, and a quiet one.
    LargestFragmentChooser hands back ammonia for cisplatin (N.N.Cl[Pt]Cl), so
    the platinum is never seen. Worse, a gadolinium contrast agent strips down to
    its DTPA-like chelator — twenty heavy atoms, nothing but C, N and O — which
    passes every later filter and lands in the set as though it were a drug.

    So: anything outside ALLOWED_ELEMENTS or COUNTERION_METALS rejects the record
    here. Permitted counterions are then checked again after stripping, against
    ALLOWED_ELEMENTS alone, so a sodium that somehow survives into the parent is
    still caught.
    """
    bad = {a.GetSymbol() for a in raw_mol.GetAtoms()} - ALLOWED_ELEMENTS - COUNTERION_METALS
    return (not bad), (",".join(sorted(bad)) if bad else "")


def parent_element_ok(mol) -> tuple[bool, str]:
    """After salt stripping the parent must contain no metal at all."""
    bad = {a.GetSymbol() for a in mol.GetAtoms()} - ALLOWED_ELEMENTS
    return (not bad), (",".join(sorted(bad)) if bad else "")


def dedup_key(mol) -> str:
    """
    Deduplicate on the representation the FINGERPRINT actually sees.

    GetMorganGenerator is built here and in ad.py without includeChirality, so
    enantiomers produce identical fingerprints. Keeping both would give each a
    leave-one-out nearest neighbour of exactly 1.0, inflating the 25th
    percentile and silently raising the in-domain threshold. Strip stereo for
    the key, keep the first structure seen.
    """
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToSmiles(flat)


def build(molecules: list, verbose_rejects: int = 8) -> tuple[list, dict]:
    stats = {
        "fetched": len(molecules),
        "no_structure": 0, "not_small_molecule": 0, "unparseable": 0,
        "bad_element": 0, "too_small": 0, "too_large": 0, "duplicate": 0,
        "kept": 0,
    }
    examples = {k: [] for k in ("no_structure", "not_small_molecule", "unparseable",
                                "bad_element", "too_small", "too_large", "duplicate")}

    def note(bucket, label):
        stats[bucket] += 1
        if len(examples[bucket]) < verbose_rejects:
            examples[bucket].append(label)

    seen, records = {}, []
    for m in molecules:
        cid = m.get("molecule_chembl_id") or "?"
        name = (m.get("pref_name") or cid).strip()

        # Client-side check: never assume a server-side filter was honoured.
        mtype = m.get("molecule_type")
        if mtype is not None and mtype != "Small molecule":
            note("not_small_molecule", "%s (%s)" % (name, mtype)); continue

        struct = m.get("molecule_structures") or {}
        smi = struct.get("canonical_smiles")
        if not smi:
            note("no_structure", name); continue

        # Elements are checked on the raw record, before salt stripping. See
        # element_ok() for why the other order silently admits chelators.
        raw = Chem.MolFromSmiles(smi)
        if raw is None:
            note("unparseable", "%s (unparseable)" % name); continue
        ok, bad = element_ok(raw)
        if not ok:
            note("bad_element", "%s (%s)" % (name, bad)); continue

        mol, canon = standardise(smi)
        if mol is None:
            note("unparseable", "%s (%s)" % (name, canon)); continue

        ok, bad = parent_element_ok(mol)
        if not ok:
            note("bad_element", "%s (%s in parent)" % (name, bad)); continue

        heavy = mol.GetNumHeavyAtoms()
        if heavy < MIN_HEAVY_ATOMS:
            note("too_small", "%s (%d)" % (name, heavy)); continue
        if heavy > MAX_HEAVY_ATOMS:
            note("too_large", "%s (%d)" % (name, heavy)); continue

        key = dedup_key(mol)
        if key in seen:
            note("duplicate", "%s = %s" % (name, seen[key])); continue
        seen[key] = name
        records.append((canon, name, cid))

    stats["kept"] = len(records)
    stats["reject_examples"] = examples
    return records, stats


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------
def percentile(sorted_vals: list, p: float) -> float:
    """Linear-interpolated percentile — identical to ad.py._percentile."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    if lo == hi:
        return round(sorted_vals[lo], 4)
    frac = k - lo
    return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 4)


def calibrate(records: list) -> dict:
    fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s, _, _ in records]
    n = len(fps)
    loo = []
    t0 = time.time()
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
        sims[i] = -1.0
        loo.append(max(sims))
        if n > 500 and i and i % 500 == 0:
            print("    %d/%d  (%.0fs)" % (i, n, time.time() - t0), flush=True)
    loo.sort()
    return {
        "n": n,
        "loo_nn_sorted": [round(v, 6) for v in loo],
        "p25": percentile(loo, 25),
        "p5": percentile(loo, 5),
        "median": percentile(loo, 50),
        "min": round(loo[0], 4),
        "max": round(loo[-1], 4),
        "seconds": round(time.time() - t0, 1),
    }


def smiles_hash(records: list) -> str:
    """Hash of the SMILES column, in file order. ad.py verifies against this."""
    h = hashlib.sha256()
    for smi, _, _ in records:
        h.update(smi.encode("utf-8")); h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-phase", default="4",
                    help="ChEMBL max_phase. 4 = approved (default). Try 3 for a denser set.")
    ap.add_argument("--page-size", type=int, default=1000)
    ap.add_argument("--pause", type=float, default=0.3, help="seconds between requests")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "_chembl_cache"))
    ap.add_argument("--out-smi", default=os.path.join(HERE, "reference_drugs.smi"))
    ap.add_argument("--out-json", default=os.path.join(HERE, "reference_calibration.json"))
    ap.add_argument("--from-cache-only", action="store_true",
                    help="use cached pages, make no network calls")
    args = ap.parse_args()

    print("RADPT applicability-domain reference set builder")
    print("=" * 62)
    print("1. Fetching approved compounds from ChEMBL (max_phase=%s)" % args.max_phase)
    if args.from_cache_only:
        mols = []
        page = 0
        while True:
            f = os.path.join(args.cache_dir, "page_%04d.json" % page)
            if not os.path.exists(f):
                break
            with open(f, "r", encoding="utf-8") as fh:
                mols.extend(json.load(fh).get("molecules", []))
            page += 1
        print("  %d records from %d cached pages" % (len(mols), page))
    else:
        mols = fetch_pages(args.max_phase, args.page_size, args.cache_dir, args.pause)
    if not mols:
        sys.exit("No records retrieved. Nothing written — the old reference set is untouched.")

    print("\n2. Standardising and filtering")
    records, stats = build(mols)
    order = ["fetched", "no_structure", "not_small_molecule", "unparseable",
             "bad_element", "too_small", "too_large", "duplicate", "kept"]
    for k in order:
        print("   %-20s %6d" % (k, stats[k]))
    print("\n   examples of what was dropped:")
    for bucket, ex in stats["reject_examples"].items():
        if ex:
            print("     %-20s %s" % (bucket, "; ".join(ex[:4])))

    if len(records) < 20:
        sys.exit("\nOnly %d compounds survived — ad.py needs at least 20. "
                 "Nothing written." % len(records))

    print("\n3. Calibrating (leave-one-out nearest neighbour, %d x %d)"
          % (len(records), len(records)))
    cal = calibrate(records)
    print("   took %.1fs" % cal["seconds"])
    print("   LOO NN similarity:  min %.3f   5th %.3f   25th %.3f   median %.3f   max %.3f"
          % (cal["min"], cal["p5"], cal["p25"], cal["median"], cal["max"]))

    FLOOR_IN, FLOOR_EX = 0.35, 0.20
    eff_in, eff_ex = max(cal["p25"], FLOOR_IN), max(cal["p5"], FLOOR_EX)
    binding = cal["p25"] < FLOOR_IN or cal["p5"] < FLOOR_EX
    print("   effective thresholds: in-domain >= %.3f, extrapolation < %.3f" % (eff_in, eff_ex))
    if binding:
        print("   NOTE: the absolute floors still bind. The calibrated percentiles are below")
        print("         them, so this set is still not dense enough for calibration to be")
        print("         doing the work. That is reported honestly by the health endpoint.")
    else:
        print("   The calibrated percentiles now exceed the floors — calibration is live.")

    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sha = smiles_hash(records)

    print("\n4. Writing files")
    with open(args.out_smi, "w", encoding="utf-8") as fh:
        fh.write("# RADPT applicability-domain reference set\n")
        fh.write("# Built %s by build_reference_set.py\n" % built)
        fh.write("# Source: ChEMBL REST API, max_phase=%s, molecule_type='Small molecule'\n"
                 % args.max_phase)
        fh.write("# Fetched %d records, kept %d after filtering.\n" % (stats["fetched"], stats["kept"]))
        fh.write("# Filters: largest fragment only (salt strip, no charge or tautomer\n")
        fh.write("#   normalisation - see the module docstring for why); elements limited to\n")
        fh.write("#   %s, plus %s permitted only as a stripped counterion;\n"
                 % (" ".join(sorted(ALLOWED_ELEMENTS)), "/".join(sorted(COUNTERION_METALS))))
        fh.write("#   %d <= heavy atoms <= %d; deduplicated on stereochemistry-stripped\n"
                 % (MIN_HEAVY_ATOMS, MAX_HEAVY_ATOMS))
        fh.write("#   canonical SMILES, because the fingerprint ignores chirality.\n")
        fh.write("# Fingerprint: %s\n" % FP_SPEC)
        fh.write("# SMILES-column sha256: %s\n" % sha)
        fh.write("# Columns: canonical_smiles<TAB>name\n")
        for smi, name, cid in records:
            fh.write("%s\t%s\n" % (smi, name.replace("\t", " ")))
    print("   %s  (%d compounds)" % (args.out_smi, len(records)))

    payload = {
        "format": "radpt-ad-calibration",
        "version": 1,
        "built": built,
        "n": cal["n"],
        "smiles_sha256": sha,
        "fingerprint": FP_SPEC,
        "source": {
            "database": "ChEMBL REST API",
            "endpoint": CHEMBL + "/molecule.json",
            "max_phase": args.max_phase,
            "molecule_type": "Small molecule",
        },
        "filters": {
            "salt_strip": "LargestFragmentChooser",
            "charge_or_tautomer_normalisation": False,
            "allowed_elements": sorted(ALLOWED_ELEMENTS),
            "counterion_metals_allowed_then_stripped": sorted(COUNTERION_METALS),
            "min_heavy_atoms": MIN_HEAVY_ATOMS,
            "max_heavy_atoms": MAX_HEAVY_ATOMS,
            "dedup": "canonical SMILES with stereochemistry removed",
        },
        "counts": {k: stats[k] for k in order},
        "loo_nn_sorted": cal["loo_nn_sorted"],
        "percentiles": {"p5": cal["p5"], "p25": cal["p25"], "median": cal["median"],
                        "min": cal["min"], "max": cal["max"]},
        "floors_applied_by_ad_py": {"in_domain": FLOOR_IN, "extrapolation": FLOOR_EX},
        "effective_thresholds": {"in_domain": eff_in, "extrapolation": eff_ex},
        "floor_is_binding": binding,
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print("   %s  (%.0f KB)" % (args.out_json, os.path.getsize(args.out_json) / 1024))

    print("\nDone. Commit both files next to ad.py and redeploy.")
    print("Then check /  — components.applicability_domain should report")
    print("reference_set_size %d and calibration_source \"precomputed\"." % len(records))
    if binding:
        print("\nExpect the health endpoint to still carry a warning. Approved-drug space")
        print("is genuinely diverse: most drugs have no close ECFP4 neighbour even among")
        print("thousands of other drugs, so the percentiles stay low and the absolute")
        print("floors keep binding. A bigger set makes the number honest, it does not")
        print("make the warning go away, and a set dense enough to lift the percentiles")
        print("above 0.35 would have to be far narrower than 'approved drugs'.")


if __name__ == "__main__":
    main()

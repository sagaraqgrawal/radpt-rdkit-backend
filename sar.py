"""
RADPT — SAR series alignment (MCS scaffold + changed-fragment extraction)
========================================================================
Given an analogue series, find what is STRUCTURALLY COMMON to it, draw every
member in the same orientation on that common core, and name what differs.

WHY THIS EXISTS
---------------
RADPT could already put several molecules side by side with a property table.
That is not SAR. Two analogues drawn independently come out in different
orientations, so the reader has to find the difference by eye before they can
connect it to a property change. On a 30-compound series across several
sub-series that is the whole cost of the exercise.

This module answers "what changed" so the frontend can set it beside
"by how much did the properties move".

WHAT IT DOES NOT DO
-------------------
Nothing here predicts, scores or ranks. It computes a maximum common
substructure, aligns depictions to it, and reports the atoms and fragments
outside it. Every output is a deterministic function of the input structures.

HONEST LIMITS — read before trusting an alignment
-------------------------------------------------
1. MCS is NP-hard. FindMCS is run under a wall-clock timeout; when that timeout
   fires the result is the best substructure found so far, NOT the true maximum.
   `mcs.completed` reports which you got. A timed-out MCS is still usable for
   depiction but must not be described as "the" common scaffold.
2. The MCS is a property of the SET. Add or remove one compound and the scaffold
   can change, which changes every alignment and every reported R-group. It is
   not an intrinsic property of any single molecule.
3. `complete_rings_only` and `ring_matches_ring_only` are ON by default because
   they give scaffolds a chemist recognises. They also make the MCS smaller than
   the graph-theoretic maximum. That is a deliberate trade of size for meaning.
4. A "changed fragment" is extracted with ReplaceCore, so it carries attachment
   points: `*CC(N)=O` is a substituent, `[4*]:cccc:[5*]` is a ring fused across
   two core positions. For a substitution series these read as true R-groups.
   For a series differing by skeletal rearrangement they are arbitrary slices.
   `mcs.coverage` (fraction of each molecule inside the MCS) is the number that
   tells you which case you are in: low coverage means do not trust the R-groups.
5. The first match is used when a molecule matches the MCS in several places
   (symmetric scaffolds). RDKit's match ordering is deterministic but arbitrary,
   so a symmetric core can attribute a substituent to either of two equivalent
   positions.
"""

from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.warning")

MAX_COMPOUNDS = 60          # hard cap: SVG payload and MCS cost both scale with this
DEFAULT_TIMEOUT = 10        # seconds of wall clock for FindMCS
MIN_USEFUL_MCS_ATOMS = 3

# Atoms outside the common core, in the frontend's accent purple.
_HL = (0.486, 0.420, 0.961, 0.35)


def _svg(mol, highlight_atoms, highlight_bonds, width, height):
    """Render one molecule, keeping whatever 2D coordinates it already carries."""
    d = rdMolDraw2D.MolDraw2DSVG(width, height)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 1.4
    o.minFontSize = 10
    o.maxFontSize = 14
    o.highlightBondWidthMultiplier = 14
    try:
        prepared = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True)
    except Exception:
        prepared = mol
    hl_a = list(highlight_atoms or [])
    hl_b = list(highlight_bonds or [])
    colors_a = {i: _HL for i in hl_a}
    colors_b = {i: _HL for i in hl_b}
    d.DrawMolecule(prepared, highlightAtoms=hl_a, highlightBonds=hl_b,
                   highlightAtomColors=colors_a, highlightBondColors=colors_b)
    d.FinishDrawing()
    txt = d.GetDrawingText()
    # strip the XML prolog; this goes straight into innerHTML, not a standalone file
    if txt.startswith("<?xml"):
        txt = txt.split("?>", 1)[-1].lstrip()
    return txt


def _r_groups(mol, core_query, outside_idxs):
    """
    Extract the substituents as R-groups carrying attachment points.

    ReplaceCore is the right tool here: it returns the sidechains with dummy
    atoms marking where they attached, so a chemist reads `*CC(N)=O` as an
    acetamide hanging off the core and `[4*]:cccc:[5*]` as a ring FUSED across
    two core positions rather than a simple substituent. A bare atom-set SMILES
    loses that distinction, and it is exactly the distinction that decides
    whether the set is a substitution series at all.
    """
    try:
        side = Chem.ReplaceCore(mol, core_query, labelByIndex=True)
        if side is not None:
            out = []
            for f in Chem.GetMolFrags(side, asMols=True, sanitizeFrags=False):
                try:
                    smi = Chem.MolToSmiles(f)
                except Exception:
                    continue
                out.append({
                    "smiles": smi,
                    "n_atoms": sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 0),
                    "attachments": sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 0),
                })
            if out:
                out.sort(key=lambda f: -f["n_atoms"])
                return out, "ReplaceCore"
    except Exception:
        pass
    return _connected_fragments(mol, outside_idxs), "atom-set fallback"


def _connected_fragments(mol, atom_idxs):
    """Fallback when ReplaceCore cannot map the core: connected pieces, no attachment points."""
    remaining = set(atom_idxs)
    frags = []
    while remaining:
        seed = remaining.pop()
        comp = {seed}
        stack = [seed]
        while stack:
            a = mol.GetAtomWithIdx(stack.pop())
            for nb in a.GetNeighbors():
                j = nb.GetIdx()
                if j in remaining:
                    remaining.discard(j)
                    comp.add(j)
                    stack.append(j)
        try:
            smi = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(comp), canonical=True)
        except Exception:
            smi = "?"
        frags.append({"smiles": smi, "n_atoms": len(comp), "attachments": None})
    frags.sort(key=lambda f: -f["n_atoms"])
    return frags


def analyse_series(compounds, reference_index=0, mcs_timeout=DEFAULT_TIMEOUT,
                   width=240, height=190, complete_rings_only=True,
                   ring_matches_ring_only=True, draw=True):
    """
    compounds: [{"name": str, "smiles": str}, ...]
    Returns a dict the frontend can render directly. Never raises on a single
    bad structure: that entry comes back valid=False and the rest proceed.
    """
    if not isinstance(compounds, list) or not compounds:
        return {"error": "provide a non-empty 'compounds' list"}
    if len(compounds) > MAX_COMPOUNDS:
        return {"error": "max %d compounds per SAR request (got %d); split the series"
                         % (MAX_COMPOUNDS, len(compounds))}

    entries = []
    for c in compounds:
        name = (c.get("name") or "").strip() or "unnamed"
        smi = (c.get("smiles") or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        entries.append({
            "name": name, "smiles": smi, "valid": mol is not None,
            "error": None if mol is not None else ("RDKit could not parse this SMILES" if smi else "no smiles"),
            "mol": mol,
        })

    valid = [e for e in entries if e["mol"] is not None]
    out = {
        "count": len(entries),
        "n_valid": len(valid),
        "mcs": {"available": False, "reason": None},
        "molecules": [],
    }

    # ---- maximum common substructure across the valid members ----
    patt = None
    if len(valid) >= 2:
        try:
            res = rdFMCS.FindMCS(
                [e["mol"] for e in valid],
                timeout=int(mcs_timeout),
                completeRingsOnly=bool(complete_rings_only),
                ringMatchesRingOnly=bool(ring_matches_ring_only),
                matchValences=False,
            )
            if res.numAtoms >= MIN_USEFUL_MCS_ATOMS and res.smartsString:
                patt = Chem.MolFromSmarts(res.smartsString)
                out["mcs"] = {
                    "available": patt is not None,
                    "smarts": res.smartsString,
                    "num_atoms": res.numAtoms,
                    "num_bonds": res.numBonds,
                    # canceled == the timeout fired, so this is the best found, not the maximum
                    "completed": not bool(res.canceled),
                    "timeout_s": int(mcs_timeout),
                    "complete_rings_only": bool(complete_rings_only),
                    "ring_matches_ring_only": bool(ring_matches_ring_only),
                    "reason": None if patt is not None else "MCS SMARTS did not parse back into a query",
                    "caveat": (
                        "Best substructure found before the timeout fired, not the proven maximum."
                        if res.canceled else
                        "Maximum common substructure under the stated ring constraints."
                    ),
                    "note": "The MCS is a property of this SET of molecules. Changing the set changes it.",
                }
            else:
                out["mcs"] = {
                    "available": False,
                    "reason": "the largest common substructure is only %d atoms, too small to align on"
                              % res.numAtoms,
                    "num_atoms": res.numAtoms,
                    "completed": not bool(res.canceled),
                }
        except Exception as e:
            out["mcs"] = {"available": False, "reason": "FindMCS failed: %s" % e}
    elif len(valid) == 1:
        out["mcs"] = {"available": False, "reason": "a common substructure needs at least two valid structures"}
    else:
        out["mcs"] = {"available": False, "reason": "no valid structures"}

    ref_idx = int(reference_index or 0)
    if not (0 <= ref_idx < len(entries)):
        ref_idx = 0
    out["reference"] = entries[ref_idx]["name"] if entries else None
    ref_mol = entries[ref_idx]["mol"] if entries else None
    if ref_mol is None and valid:
        ref_mol = valid[0]["mol"]

    # ---- 2D template so every member is drawn in the same orientation ----
    #
    # The template is laid out from the SMARTS query, which is correct for
    # alignment. It is WRONG to show the user: a query mol draws its atoms as
    # "?" marks, which reads as a broken structure rather than a scaffold. So
    # the picture of the core is taken from the reference molecule's own matched
    # atoms, which is a real chemical fragment a chemist can read.
    template = None
    if patt is not None:
        try:
            tmpl = Chem.Mol(patt)
            AllChem.Compute2DCoords(tmpl)
            template = tmpl
        except Exception as e:
            out["mcs"]["align_error"] = "could not lay out the MCS template: %s" % e

        core_mol = None
        if ref_mol is not None:
            try:
                cm = ref_mol.GetSubstructMatch(patt)
                if cm:
                    core_smi = Chem.MolFragmentToSmiles(ref_mol, atomsToUse=list(cm), canonical=True)
                    out["mcs"]["core_smiles"] = core_smi
                    out["mcs"]["core_from"] = out["reference"]
                    core_mol = Chem.MolFromSmiles(core_smi)
            except Exception:
                core_mol = None
        if draw:
            try:
                if core_mol is not None:
                    if template is not None:
                        AllChem.GenerateDepictionMatching2DStructure(core_mol, template, acceptFailure=True)
                    else:
                        AllChem.Compute2DCoords(core_mol)
                    out["mcs"]["svg"] = _svg(core_mol, [], [], width, height)
                elif template is not None:
                    # last resort: the query depiction, flagged so the "?" atoms are explained
                    out["mcs"]["svg"] = _svg(template, [], [], width, height)
                    out["mcs"]["svg_is_query"] = True
            except Exception as e:
                out["mcs"]["draw_error"] = str(e)

    coverages = []
    for e in entries:
        mol = e.pop("mol")
        rec = {"name": e["name"], "smiles": e["smiles"], "valid": e["valid"], "error": e["error"]}
        if mol is None:
            out["molecules"].append(rec)
            continue

        heavy = mol.GetNumHeavyAtoms()
        rec["heavy_atoms"] = heavy
        match = ()
        if patt is not None:
            try:
                match = mol.GetSubstructMatch(patt)
            except Exception:
                match = ()

        rec["mcs_match"] = bool(match)
        if match:
            inside = set(match)
            outside = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in inside]
            hl_bonds = [b.GetIdx() for b in mol.GetBonds()
                        if b.GetBeginAtomIdx() not in inside or b.GetEndAtomIdx() not in inside]
            cov = round(len(inside) / float(mol.GetNumAtoms()), 4) if mol.GetNumAtoms() else 0.0
            coverages.append(cov)
            rec["mcs_atoms"] = len(inside)
            rec["changed_atoms"] = len(outside)
            rec["coverage"] = cov
            rec["changed_fragments"], rec["r_group_method"] = _r_groups(mol, patt, outside)
            if template is not None:
                try:
                    AllChem.GenerateDepictionMatching2DStructure(mol, template, acceptFailure=True)
                    rec["aligned"] = True
                except Exception:
                    AllChem.Compute2DCoords(mol)
                    rec["aligned"] = False
            else:
                AllChem.Compute2DCoords(mol)
                rec["aligned"] = False
            if draw:
                rec["svg"] = _svg(mol, outside, hl_bonds, width, height)
        else:
            # No MCS, or this member does not contain it. Draw it plainly and say so.
            rec["changed_atoms"] = None
            rec["changed_fragments"] = []
            rec["aligned"] = False
            if patt is not None:
                rec["note"] = "this structure does not contain the series MCS, so it is drawn unaligned"
            try:
                AllChem.Compute2DCoords(mol)
            except Exception:
                pass
            if draw:
                rec["svg"] = _svg(mol, [], [], width, height)

        out["molecules"].append(rec)

    if coverages:
        out["mcs"]["coverage_min"] = round(min(coverages), 4)
        out["mcs"]["coverage_mean"] = round(sum(coverages) / len(coverages), 4)
        # Low coverage means the "R-groups" are big arbitrary slices, not substituents.
        if out["mcs"].get("available") and out["mcs"]["coverage_mean"] < 0.5:
            out["mcs"]["low_coverage_warning"] = (
                "On average only %d%% of each structure sits inside the common core. These "
                "compounds are not a substitution series, so the changed fragments below are "
                "arbitrary slices rather than R-groups. Read the alignment with suspicion."
                % round(100 * out["mcs"]["coverage_mean"])
            )
    return out

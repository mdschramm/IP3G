"""
Donor-level covariate join: sex, age, tumor stage, tumor grade.

The four original RNAseqDB attributes (tissue/condition/subtype/source) are all
derived from a matrix filename plus a TCGA barcode, so rnaseqdb_loader never
opens a clinical table. These four are different: they exist only in external
metadata and have to be joined on by donor.

WHY TWO SENTINELS AND NOT ONE
    UNKNOWN means "this sample has a value, nobody recorded it".
    NOT_APPLICABLE means "this concept does not apply to this sample".

    GTEx donors are non-diseased postmortem donors, so a GTEx sample has no
    tumor stage at all -- it is not a missing measurement. Collapsing the two
    into one level would make that level a perfect proxy for source == "gtex",
    and the stage embedding table would partly learn "is this GTEx" instead of
    anything about stage. Both are real vocabulary values and both are distinct
    from the classifier-free-guidance null token, exactly as SUBTYPE_NONE is
    (see label_frame's "NULL TOKENS ARE NOT PART OF THE VOCABULARY").

WHY AGE IS BINNED BY DECADE
    Age is ordinal with no natural threshold, so the rule is to bin as finely as
    the data supports and let consumers aggregate afterwards -- bins can always
    be merged at sampling time, never split. GTEx publishes age ONLY in 10-year
    brackets, so decades are the finest resolution both halves of the corpus
    share; anything finer means dropping GTEx from the age axis entirely.
    Decades express the standard clinical thresholds as unions: <40 = {20-29,
    30-39}, <50 adds 40-49, >=70 = {70-79, 80+}. They cannot express >=65,
    because 60-69 straddles it; that is the accepted cost.

SOURCES
    GTEx sex + age   data/clinical/GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt
                     Public, no dbGaP. Keyed by SUBJID (= GTEX-1117F).
                     SEX is coded 1=male, 2=female; AGE is already bracketed.
    TCGA everything  Survival_SupplementalTable_S1_20171025_xena_sp (repo root)
                     Liu et al. 2018, Cell, "An Integrated TCGA Pan-Cancer
                     Clinical Data Resource". Keyed by _PATIENT.

USAGE
    from preprocessing.covariate_join import CovariateTables
    tables = CovariateTables.load()
    tables.covariates_for("TCGA-GU-A42P-01A-11R-A23W-07", "tcga", "tumor")
    # -> {"sex": "male", "age": "60-69", "stage": "II", "grade": "high"}
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass

COVARIATES = ("sex", "age", "stage", "grade")

# Both are real vocabulary values. See the module docstring.
UNKNOWN = "unknown"
NOT_APPLICABLE = "not_applicable"

# Repo root, alongside GTEX_phenotype and TCGA_phenotype_*, which is where this
# project keeps phenotype tables. Also keeps it out of data/, which .dockerignore
# excludes wholesale — these two tables are baked into the image by the Dockerfile.
GTEX_SUBJECT_FILE = "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
GTEX_SUBJECT_URL = (
    "https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/"
    "GTEx_Analysis_v8_Annotations_SubjectPhenotypesDS.txt"
)
TCGA_CLINICAL_FILE = "Survival_SupplementalTable_S1_20171025_xena_sp"
GTEX_PHENOTYPE_FILE = "GTEX_phenotype"

# Values the Xena table uses for "no data". Checked against the real file: every
# one of these appears in at least one of the four columns we read.
_MISSING = {
    "", "NA", "[Not Available]", "[Not Applicable]", "[Unknown]",
    "[Not Evaluated]", "[Discrepancy]",
}

# GTEx's own bracket labels, extended with 80+ for TCGA (GTEx tops out at 70-79).
AGE_BINS = ("20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+")

_GTEX_SEX_CODES = {"1": "male", "2": "female"}

# Longest-first alternation is load-bearing: "Stage IVA" must match IV, not I,
# and "Stage IIIC2" must match III, not II. Python's re alternation is
# first-match, not longest-match, so the order here is the whole mechanism.
#
# Deliberately NOT anchored at the right. A trailing \b would break every
# substage: in "Stage IVA" there is no word boundary between V and A, so IV
# would fail, then III/II/I would fail too, and the whole string would come
# back UNKNOWN. That silently drops 3,256 of the 5,641 staged TCGA rows.
_STAGE_RE = re.compile(r"^Stage\s+(IV|III|II|I)")

# G1/G2 vs G3/G4 is the standard low/high dichotomy. GX means "cannot be
# assessed", which is UNKNOWN rather than a grade. A handful of cohorts report
# the words instead of the codes.
_GRADE_MAP = {
    "G1": "low", "G2": "low", "Low Grade": "low",
    "G3": "high", "G4": "high", "High Grade": "high",
}


# ------------------------------------------------------------------- keys --

# These two mirror classifer/training_data.py:donor_of exactly. They are
# duplicated rather than imported because preprocessing/ must not depend on
# classifer/. If donor_of changes, change these with it.

def gtex_subject_key(sample_id: str) -> str:
    """GTEX-1117F-0226-SM-5GZZ7 -> GTEX-1117F (the SUBJID in the subject file)."""
    return "-".join(sample_id.split("-")[:2])


def tcga_patient_key(sample_id: str) -> str:
    """TCGA-GU-A42P-01A-11R-A23W-07 -> TCGA-GU-A42P (the _PATIENT in Xena)."""
    return "-".join(sample_id.split("-")[:3])


# ------------------------------------------------------------ normalizers --

def bin_age(years: float) -> str:
    """Map an integer age onto GTEx's decade brackets.

    Ages below 20 are folded into 20-29 rather than given their own bin: there
    are 18 such samples in TCGA (minimum 15) and GTEx has no bracket below
    20-29, so a separate level would be TCGA-only and near-empty.
    """
    decade = int(years) // 10 * 10
    if decade < 20:
        return AGE_BINS[0]
    if decade >= 80:
        return "80+"
    return f"{decade}-{decade + 9}"


def normalize_sex(raw: str | None) -> str:
    """'MALE'/'male'/'Male' -> 'male'. Anything unrecognized -> UNKNOWN."""
    if raw is None:
        return UNKNOWN
    value = raw.strip().lower()
    return value if value in ("male", "female") else UNKNOWN


def normalize_stage(raw: str | None) -> str:
    """'Stage IIIC2' -> 'III'. 'Stage X', '[Discrepancy]', blank -> UNKNOWN.

    Collapses the sub-stages (IA/IB/IB1/...) to the four roman-numeral groups.
    The substages are not comparable across cancer types -- breast IIA and
    cervix IIA are staged on different criteria -- and splitting them would
    give a 16-level vocabulary with mostly-singleton cells.
    """
    if raw is None or raw.strip() in _MISSING:
        return UNKNOWN
    match = _STAGE_RE.match(raw.strip())
    return match.group(1) if match else UNKNOWN


def normalize_grade(raw: str | None) -> str:
    """'G3' -> 'high', 'G1' -> 'low', 'GX'/blank -> UNKNOWN."""
    if raw is None:
        return UNKNOWN
    return _GRADE_MAP.get(raw.strip(), UNKNOWN)


# ----------------------------------------------------------------- tables --

def _require(path: str, what: str, how: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found at {path}\n{how}")
    return path


def load_gtex_subjects(path: str = GTEX_SUBJECT_FILE) -> dict[str, tuple[str, str]]:
    """SUBJID -> (sex, age_bin). GTEx's AGE column is already bracketed."""
    _require(path, "GTEx subject phenotypes", f"Fetch it (~20 KB, public):\n"
             f"  mkdir -p {os.path.dirname(path)} && curl -sS -o {path} \\\n"
             f"    {GTEX_SUBJECT_URL}")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sex = _GTEX_SEX_CODES.get(row["SEX"].strip(), UNKNOWN)
            age = row["AGE"].strip()
            out[row["SUBJID"].strip()] = (sex, age if age in AGE_BINS else UNKNOWN)
    return out


def load_tcga_clinical(path: str = TCGA_CLINICAL_FILE) -> dict[str, dict[str, str]]:
    """_PATIENT -> normalized {sex, age, stage, grade}.

    Stage reads ajcc_pathologic_tumor_stage and falls back to clinical_stage.
    The two columns are near-disjoint, not redundant: only 641 of 6,825 corpus
    rows carry both (they agree on 76% of those, the rest being the usual
    post-resection upstaging), and the cohorts that are clinically staged --
    cervix, uterus -- are mostly absent from the pathologic column. Taking the
    union lifts stage coverage from 82.7% to 90.7% of TCGA.
    """
    _require(path, "TCGA clinical table (TCGA-CDR, Liu et al. 2018)",
             "Download Survival_SupplementalTable_S1_20171025_xena_sp from\n"
             "  https://xenabrowser.net/datapages/?dataset="
             "Survival_SupplementalTable_S1_20171025_xena_sp"
             "&host=https%3A%2F%2Fpancanatlas.xenahubs.net")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            age_raw = row.get("age_at_initial_pathologic_diagnosis", "").strip()
            try:
                age = bin_age(float(age_raw))
            except ValueError:
                age = UNKNOWN
            stage = normalize_stage(row.get("ajcc_pathologic_tumor_stage"))
            if stage == UNKNOWN:
                stage = normalize_stage(row.get("clinical_stage"))
            out[row["_PATIENT"].strip()] = {
                "sex": normalize_sex(row.get("gender")),
                "age": age,
                "stage": stage,
                "grade": normalize_grade(row.get("histological_grade")),
            }
    return out


def load_gtex_sample_sex(path: str = GTEX_PHENOTYPE_FILE) -> dict[str, str]:
    """SAMPID -> sex, from the in-repo GTEX_phenotype `_gender` column.

    Only used by verify_gtex_sex_agreement. It is a second, independent
    reading of the same fact, at sample level rather than subject level.
    """
    _require(path, "GTEX_phenotype", "It ships with the repo; expected at the root.")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            out[row["Sample"].strip()] = normalize_sex(row.get("_gender"))
    return out


@dataclass(frozen=True)
class CovariateTables:
    """The joined metadata, keyed as the corpus's sample_ids reduce to."""

    gtex_subjects: dict[str, tuple[str, str]]
    tcga_patients: dict[str, dict[str, str]]

    @classmethod
    def load(cls, gtex_path: str = GTEX_SUBJECT_FILE,
             tcga_path: str = TCGA_CLINICAL_FILE) -> "CovariateTables":
        return cls(load_gtex_subjects(gtex_path), load_tcga_clinical(tcga_path))

    def covariates_for(self, sample_id: str, source: str, condition: str) -> dict[str, str]:
        """The four covariate values for one sample.

        `source` and `condition` come from the filename-derived labels, and are
        what decide applicability: stage and grade are properties of a tumor, so
        they are NOT_APPLICABLE for every GTEx sample and for TCGA's
        tumor-adjacent normals. The normal-tissue case is a judgment call -- the
        *patient* has a stage, the normal *sample* does not -- resolved toward
        NOT_APPLICABLE so that "a staged sample" means one thing throughout.
        """
        if source == "gtex":
            sex, age = self.gtex_subjects.get(gtex_subject_key(sample_id), (UNKNOWN, UNKNOWN))
            return {"sex": sex, "age": age,
                    "stage": NOT_APPLICABLE, "grade": NOT_APPLICABLE}

        record = self.tcga_patients.get(tcga_patient_key(sample_id))
        if record is None:
            record = {"sex": UNKNOWN, "age": UNKNOWN, "stage": UNKNOWN, "grade": UNKNOWN}
        tumor = condition == "tumor"
        return {
            "sex": record["sex"],
            "age": record["age"],
            "stage": record["stage"] if tumor else NOT_APPLICABLE,
            "grade": record["grade"] if tumor else NOT_APPLICABLE,
        }


def verify_gtex_sex_agreement(sample_ids, tables: CovariateTables,
                              path: str = GTEX_PHENOTYPE_FILE) -> int:
    """Cross-check subject-level sex against GTEX_phenotype's sample-level column.

    Two independent files recording the same fact; they agree on all 2,322 GTEx
    rows of the corpus today. Raises on any disagreement, which would mean the
    subject-key reduction is wrong -- a silent failure mode that would otherwise
    only show up as a degraded sex embedding after eight hours of training.
    Returns the number of rows compared.
    """
    by_sample = load_gtex_sample_sex(path)
    compared = 0
    for sid in sample_ids:
        expected = by_sample.get(sid)
        if expected is None or expected == UNKNOWN:
            continue
        got = tables.gtex_subjects.get(gtex_subject_key(sid), (UNKNOWN, UNKNOWN))[0]
        if got != expected:
            raise ValueError(
                f"GTEx sex disagreement for {sid}: subject file says {got!r}, "
                f"GTEX_phenotype says {expected!r}"
            )
        compared += 1
    return compared

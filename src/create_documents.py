
import pymupdf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = ROOT / "data/documents"

DOC_DIR.mkdir(parents=True, exist_ok=True)

documents = {
    "demo_maintenance_manual.pdf": [
        """Equipment Maintenance Manual

Demonstration document only.

Equipment condition is evaluated using rotational
speed, torque, process temperature and tool wear.

When abnormal conditions are detected, maintenance
personnel should review sensor data and equipment
inspection records.

AI predictions must be reviewed by qualified personnel
before any changes to operating conditions.""",

        """Machine Failure Monitoring

The predictive maintenance model estimates failure
risk from operational measurements.

High predicted risk indicates the need for additional
inspection rather than confirmed equipment failure.

The model output should not replace approved safety
procedures or equipment-specific operating limits."""
    ],

    "demo_quality_inspection.pdf": [
        """Industrial Quality Inspection

Demonstration document only.

Surface defects include cracks, blowholes, breaks,
fraying and uneven surfaces.

Vision AI classifies product images as normal
or defective.

Defective classifications require additional review
by quality control personnel."""
    ],

    "demo_optimization_guideline.pdf": [
        """Process Optimization Guideline

Demonstration document only.

The optimization objective is to minimize the
predicted machine failure risk.

Decision variables are rotational speed and torque.

For this prototype, speed, torque and mechanical
power changes are constrained to plus or minus 10%.

These constraints are demonstration assumptions,
not validated industrial safety limits.

All recommended conditions require human approval."""
    ]
}

for filename, pages in documents.items():

    output = DOC_DIR / filename

    if output.exists():
        continue

    with pymupdf.open() as doc:

        for text in pages:
            page = doc.new_page()

            page.insert_text(
                (50, 50),
                text,
                fontsize=11
            )

        doc.save(output)

    print("Created:", filename)

print("\nDocument preparation completed.")

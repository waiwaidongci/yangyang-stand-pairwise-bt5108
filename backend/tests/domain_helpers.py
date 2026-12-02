"""Shared builders for domain tests."""
from src.domain.contract import Parameters
from src.domain.fixture import sample_rows


def default_params():
    return Parameters()


def fixture_rows():
    return sample_rows()


def dense_rows(sections, repeats=4, hours=12.0):
    """Complete graph among labeled stands, with both orientations and both labels."""
    stands = [f"stand-{i + 1:02d}" for i in range(len(sections))]
    section_of = dict(zip(stands, sections))
    rows = []
    counter = 0
    for i in range(len(stands)):
        for j in range(i + 1, len(stands)):
            for rep in range(repeats):
                counter += 1
                if rep % 2 == 0:
                    left, right = stands[i], stands[j]
                else:
                    left, right = stands[j], stands[i]
                rows.append({
                    "id": f"vote-{counter:04d}",
                    "left_stand": left,
                    "right_stand": right,
                    "left_section": section_of[left],
                    "right_section": section_of[right],
                    "left_rehearsal_hours": hours,
                    "right_rehearsal_hours": hours,
                    "left_first": (i + rep) % 2,
                })
    return rows

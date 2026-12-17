from dataclasses import dataclass


# Study-specific eligibility is enforced upstream, never by a list of participant IDs here.
EXCLUDED = frozenset()
VIEWS = ("Coronal", "Axial", "Sagittal")
REVIEW_STATES = ("draft", "in_progress", "reviewed", "uncertain", "outside_fov")


@dataclass(frozen=True)
class Muscle:
    value: int
    key: str
    title: str
    sources: tuple[str, ...]
    color: tuple[int, int, int]
    required: bool = True


_TYPES = (
    ("MR", "Medial rectus", ("medial_rectus_muscle",), (245, 77, 71)),
    ("LR", "Lateral rectus", ("lateral_rectus_muscle",), (76, 219, 100)),
    ("IR", "Inferior rectus", ("inferior_rectus_muscle",), (245, 218, 67)),
    ("SR_LPS", "SR / levator", ("superior_rectus_muscle", "levator_palpebrae_superioris"), (251, 157, 64)),
    ("SO", "Superior oblique", ("superior_oblique_muscle",), (240, 95, 188)),
    ("IO", "Inferior oblique", ("inferior_oblique_muscle",), (162, 125, 247)),
    ("ON", "Optic nerve", ("optic_nerve",), (60, 210, 235)),
)
MUSCLES = tuple(
    Muscle(2 * group + side_index + 1, f"{side}_{key}", f"{side} {title}",
           tuple(f"{name}_{suffix}" for name in names), color, group < 5)
    for group, (key, title, names, color) in enumerate(_TYPES)
    for side_index, (side, suffix) in enumerate((("L", "left"), ("R", "right")))
)
BY_ID = {item.value: item for item in MUSCLES}
CLASS_MAP = {str(item.value): item.key for item in MUSCLES}
T1_SIX_PROFILE = "t1_mr_lr_on"
T1_SIX_IDS = (1, 2, 3, 4, 13, 14)


def geometry(image):
    return {"size_xyz": list(image.GetSize()), "spacing_xyz": list(image.GetSpacing()),
            "origin_lps": list(image.GetOrigin()), "direction": list(image.GetDirection())}

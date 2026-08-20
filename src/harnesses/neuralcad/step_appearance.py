"""Per-solid colour recovered from a STEP file's own presentation entities.

The benchmark's STEP sources carry real appearance.  ``B7A2N74ZJBF9MZHU``, the
coffee machine of request 22, holds six ``COLOUR_RGB`` entities, sixty-seven
``STYLED_ITEM`` entities, and one ``PRESENTATION_STYLE_ASSIGNMENT`` literally
named ``Opaque(25,25,25)`` -- the black of the "black lever" the request names.

The harness discarded all of it.  ``grounded_views._step_display_shapes`` asked
``cq.Assembly.load`` for the file, that call raises ``ValueError: Step file does
not contain an assembly`` on every single-level source, and the ``except`` branch
painted the whole model one flat grey.  The renders the visual judge sees were
therefore uniformly grey, and a judge asked to resolve "the black lever" had no
choice but to invent which solid was black.  It did: on request 22 it justified a
3.53 mm^2 tab face by asserting that one candidate "is the narrow black lever"
and the other "the larger light-colored handle", of two objects rendered in the
same grey.

This module reads the presentation entities directly through
``STEPCAFControl_Reader`` and ``XCAFDoc_ColorTool``, which works whether or not
the file declares an assembly, and reports the colourless case as a value rather
than as an exception side effect.  Two consumers exist:

* the renderer, through :func:`step_display_scene`, so the images carry the
  model's own colours instead of one grey;
* the planner, through :func:`source_solid_appearance`, which publishes what
  each solid actually measures so an appearance claim can be checked.

**Measured colour refutes claims; it must never filter candidates.**  The
temptation on request 22 is obvious and it is wrong.  The request says "black
lever"; 38 of the 56 solids are black; that looks like a free 68% narrowing.
The solid the ground-truth edit actually moves is the portafilter handle, whose
CAD colour is sRGB (245, 245, 246) -- near-white.  The black object is the
rotating dial panel, which the edit does not touch.  The requester was
describing the real espresso machine, not the CAD file.  A "black" filter keeps
nine of twenty-eight candidate groups and throws away the correct one, so it
would have guaranteed the wrong answer on the exact case that motivated reading
colour at all.

What measured colour is good for is the opposite direction.  The focus judge
wrote "TG08 is the narrow black lever ... TG10 is the larger light-colored
central projecting handle" and chose TG08.  TG08 is ``solid:0004``, a
12.4 x 61.9 x 9.1 mm dial pointer, and it measures sRGB (251, 250, 245): the
first half of that sentence is false and is now checkable against a published
number, while the second half is true and was the reason the judge discarded the
right answer.  :func:`group_color_names` resolves a
candidate group of any kind to the colours its owning solids measure, and
:func:`color_names_agree` compares one against a claimed word; together they let
a later stage refute a sentence like that.  Nothing in this module ranks,
filters, or down-weights a candidate, and nothing should.

Handles are never invented here.  A solid read through the XCAF document is
matched to the harness's existing handle by the exact payload the handle is
hashed from (:func:`~.observer._raw_feature`), so colour is keyed like every
other feature attribute and no handle changes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import cadquery as cq
from OCP.IFSelect import IFSelect_ReturnStatus  # ty: ignore[unresolved-import]
from OCP.Quantity import Quantity_Color  # ty: ignore[unresolved-import]
from OCP.STEPCAFControl import STEPCAFControl_Reader  # ty: ignore[unresolved-import]
from OCP.TCollection import TCollection_ExtendedString  # ty: ignore[unresolved-import]
from OCP.TDF import TDF_LabelSequence  # ty: ignore[unresolved-import]
from OCP.TDocStd import TDocStd_Document  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_ShapeEnum  # ty: ignore[unresolved-import]
from OCP.TopExp import TopExp_Explorer  # ty: ignore[unresolved-import]
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool  # ty: ignore[unresolved-import]
from pydantic import Field, JsonValue

from .models import GeometricFeature, SceneSnapshot, StrictModel, Vector3
from .observer import _raw_feature, _shape_records

COLOR_DECIMALS = 6
"""Channel rounding.  STEP writes doubles; six decimals is below any display step."""

NEUTRAL_SATURATION = 0.12
"""Below this HSV saturation a colour is achromatic and gets a grey-scale name.

Measured on the public sources: the off-whites a CAD system emits for uncoloured
plastic sit at 0.03-0.06 saturation, while the least saturated named colour in
the benchmark is well above 0.2.  Nothing falls in the gap.
"""

BLACK_VALUE = 0.18
"""At or below this HSV value a colour is named black regardless of its hue.

``Opaque(25,25,25)`` is 0.098; the next-darkest body colour measured across the
48 public sources is far above it.
"""

WHITE_VALUE = 0.85
"""At or above this value an achromatic colour is named white rather than grey."""

DARK_VALUE = 0.35
"""Below this value a chromatic colour is qualified as ``dark``."""

BROWN_VALUE = 0.60
"""Orange below this value is named brown, which is what a human calls it."""

PLANNER_APPEARANCE_LIMIT = 8
"""Cap on the colour groups transmitted to a model.

A group is one colour, not one solid, so eight groups describe a part with any
number of solids.  No public source carries more than five distinct colours.
"""

_HUE_BANDS: tuple[tuple[float, str], ...] = (
    (15.0, "red"),
    (45.0, "orange"),
    (70.0, "yellow"),
    (165.0, "green"),
    (195.0, "cyan"),
    (255.0, "blue"),
    (285.0, "purple"),
    (345.0, "pink"),
)
"""Upper hue bound in degrees for each named band; above the last band is red."""

COLOR_WORDS: dict[str, str] = {
    "black": "black",
    "blue": "blue",
    "brown": "brown",
    "cyan": "cyan",
    "gray": "grey",
    "green": "green",
    "grey": "grey",
    "magenta": "pink",
    "orange": "orange",
    "pink": "pink",
    "purple": "purple",
    "red": "red",
    "silver": "grey",
    "teal": "cyan",
    "turquoise": "cyan",
    "violet": "purple",
    "white": "white",
    "yellow": "yellow",
}
"""Request words that name a colour, mapped onto the names this module emits.

Deliberately excludes material words that only imply a colour ("steel",
"aluminium") and words that are usually something else in a CAD request
("light", "dark", "gold" as a finish).  A word here is a ranking signal, so a
false positive costs order and never availability.
"""

_COLOR_WORD_PATTERN = re.compile(
    r"\b(" + "|".join(sorted(COLOR_WORDS)) + r")\b",
    re.IGNORECASE,
)

ColorEvidence = Literal["solid_style", "root_style"]
"""Where one solid's colour came from.

There is deliberately no per-face path.  Measured across the 48 public sources,
all 375 coloured solids carry a style on the solid itself; request 22's file
does style eleven individual faces, but every one of them sits on a solid that
already carries the same colour, so a face path would never fire.  It could not
be tested either: ``STEPCAFControl_Writer`` would not round-trip a face style
authored through ``XCAFDoc_ShapeTool.AddSubShape``.  If a source ever appears
whose solids are unstyled and whose faces are not, the place to add it is
:func:`_colored_solids`, between the solid lookup and the root fallback.
"""
ColorSource = Literal["step_presentation", "step_assembly", "none"]

FALLBACK_DISPLAY_RGB: Vector3 = (0.72, 0.75, 0.78)
"""The flat grey used only for a file that genuinely carries no colour."""


def color_name(rgb: Vector3) -> str:
    """Name one RGB triple by a fixed rule, with no perceptual model involved.

    The rule is stated so a reader can predict it: value below
    :data:`BLACK_VALUE` is ``black``; saturation below
    :data:`NEUTRAL_SATURATION` is ``white`` or ``grey`` by value; everything else
    takes its hue band, qualified ``dark`` below :data:`DARK_VALUE`, with dark
    orange renamed ``brown``.
    """

    red, green, blue = (max(0.0, min(1.0, float(channel))) for channel in rgb)
    value = max(red, green, blue)
    lowest = min(red, green, blue)
    if value <= BLACK_VALUE:
        return "black"
    saturation = (value - lowest) / value
    if saturation < NEUTRAL_SATURATION:
        return "white" if value >= WHITE_VALUE else "grey"
    span = value - lowest
    if value == red:
        hue = 60.0 * (((green - blue) / span) % 6.0)
    elif value == green:
        hue = 60.0 * (((blue - red) / span) + 2.0)
    else:
        hue = 60.0 * (((red - green) / span) + 4.0)
    name = next((label for bound, label in _HUE_BANDS if hue < bound), "red")
    if name == "orange" and value < BROWN_VALUE:
        return "brown"
    if value < DARK_VALUE:
        return f"dark {name}"
    return name


def requested_color_names(text: str) -> tuple[str, ...]:
    """Return the colour names a request mentions, in first-appearance order."""

    found: list[str] = []
    for match in _COLOR_WORD_PATTERN.finditer(text):
        name = COLOR_WORDS[match.group(1).lower()]
        if name not in found:
            found.append(name)
    return tuple(found)


def color_names_agree(candidate: str, requested: str) -> bool:
    """Whether a solid's colour name satisfies a requested colour word.

    ``dark blue`` satisfies ``blue``, and ``black`` never satisfies ``grey``:
    the qualifier is dropped, the base name must match exactly.
    """

    return candidate.removeprefix("dark ") == requested


class SolidAppearance(StrictModel):
    """One source solid's colour, keyed by its existing harness handle.

    ``rgb`` is sRGB in 0..1, the space the STEP file wrote and a human reads.
    """

    handle: str = Field(min_length=1)
    rgb: Vector3
    color_name: str = Field(min_length=1)
    evidence: ColorEvidence


class SourceAppearance(StrictModel):
    """Every coloured solid of one source, or an explicit statement that none is."""

    source_sha256: str = Field(min_length=64, max_length=64)
    carries_color: bool
    reason: str = Field(min_length=1)
    solids: tuple[SolidAppearance, ...] = ()

    @property
    def by_handle(self) -> dict[str, SolidAppearance]:
        return {item.handle: item for item in self.solids}

    def handles_named(self, requested: str) -> tuple[str, ...]:
        """Solid handles whose colour satisfies one requested colour word."""

        return tuple(
            item.handle
            for item in self.solids
            if color_names_agree(item.color_name, requested)
        )


@dataclass(frozen=True, slots=True)
class DisplayScene:
    """Shapes plus the colour to shade each of them, and where that colour came from."""

    shapes: tuple[tuple[cq.Shape, Vector3], ...]
    color_source: ColorSource

    @property
    def carries_color(self) -> bool:
        return self.color_source != "none"


def _document(step_path: str) -> tuple[Any, Any, Any] | None:
    """Read one STEP into an XCAF document, or return ``None`` if it will not.

    The document is returned with the two tools even though no caller reads it.
    That is deliberate: the tools are handles into the document's label tree, and
    dropping the last Python reference to the document frees the tree underneath
    them -- measured, the shape tool then reports zero free shapes for a file
    that has one.
    """

    document = TDocStd_Document(TCollection_ExtendedString("neuralcad-appearance"))
    reader = STEPCAFControl_Reader()
    reader.SetColorMode(True)
    reader.SetNameMode(True)
    reader.SetLayerMode(True)
    if reader.ReadFile(step_path) != IFSelect_ReturnStatus.IFSelect_RetDone:
        return None
    if not reader.Transfer(document):
        return None
    main = document.Main()
    return (
        document,
        XCAFDoc_DocumentTool.ShapeTool_s(main),
        XCAFDoc_DocumentTool.ColorTool_s(main),
    )


def _shape_color(color_tool: Any, shape: Any) -> Vector3 | None:
    """Linear RGB for one shape, or ``None`` when the file styles it nowhere.

    Both lookups are needed and neither subsumes the other, measured on the
    public sources.  ``GetInstanceColor`` resolves a style attached through the
    assembly structure, which is the only path that finds anything on the twelve
    solids of the linkage of request 1 -- its two red platforms are styled per
    instance, and ``GetColor`` returns nothing for all twelve.  ``GetColor``
    resolves a style attached to the shape itself, which is the path that finds
    the 38 black solids of the coffee machine of request 22.  The instance
    lookup is asked first because an instance style overrides the style of the
    body it instantiates.
    """

    color = Quantity_Color()
    for lookup in (color_tool.GetInstanceColor, color_tool.GetColor):
        for kind in (
            XCAFDoc_ColorType.XCAFDoc_ColorSurf,
            XCAFDoc_ColorType.XCAFDoc_ColorGen,
        ):
            if lookup(shape, kind, color):
                return (
                    round(float(color.Red()), COLOR_DECIMALS),
                    round(float(color.Green()), COLOR_DECIMALS),
                    round(float(color.Blue()), COLOR_DECIMALS),
                )
    return None


def display_rgb(linear_rgb: Vector3) -> Vector3:
    """Convert an OpenCascade linear-RGB triple to the sRGB a human reads.

    ``Quantity_Color`` stores linear RGB, so the black of request 22 arrives as
    0.0097 where the STEP file wrote sRGB 25/255 = 0.098, and a light grey
    arrives as 0.60 where the file wrote 0.80.  Colour *names* have to be
    decided in sRGB or the thresholds mean nothing: every mid-tone would be
    named far darker than it looks.  Rendering keeps the linear values, which is
    what the viewer expects.
    """

    return (
        round(
            Quantity_Color.Convert_LinearRGB_To_sRGB_s(linear_rgb[0]), COLOR_DECIMALS
        ),
        round(
            Quantity_Color.Convert_LinearRGB_To_sRGB_s(linear_rgb[1]), COLOR_DECIMALS
        ),
        round(
            Quantity_Color.Convert_LinearRGB_To_sRGB_s(linear_rgb[2]), COLOR_DECIMALS
        ),
    )


def _sub_shapes(root: Any, kind: TopAbs_ShapeEnum) -> list[Any]:
    explorer = TopExp_Explorer(root, kind)
    found: list[Any] = []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


@dataclass(frozen=True, slots=True)
class _SolidReading:
    """Every solid the XCAF document holds, and whether they are the whole file."""

    solids: tuple[tuple[Any, Vector3 | None, ColorEvidence], ...]
    covers_every_face: bool
    """False when the file holds faces that belong to no solid.

    Rendering solid by solid is what makes per-solid colour possible, and it
    silently drops any free shell or face the old whole-root render did show.
    Measured on the 48 public sources this never happens -- every one of their
    52,006 faces belongs to a solid -- but a candidate STEP or a future source
    need not be so tidy, so the fact is carried rather than assumed.
    """


def _colored_solids(step_path: str) -> _SolidReading:
    """Every solid of the file with the colour its own presentation entities give it."""

    tools = _document(step_path)
    if tools is None:
        return _SolidReading(solids=(), covers_every_face=False)
    _document_keepalive, shape_tool, color_tool = tools
    labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(labels)
    output: list[tuple[Any, Vector3 | None, ColorEvidence]] = []
    root_faces = 0
    solid_faces = 0
    for index in range(1, labels.Length() + 1):
        root = shape_tool.GetShape_s(labels.Value(index))
        root_rgb = _shape_color(color_tool, root)
        root_faces += len(_sub_shapes(root, TopAbs_ShapeEnum.TopAbs_FACE))
        for solid in _sub_shapes(root, TopAbs_ShapeEnum.TopAbs_SOLID):
            solid_faces += len(_sub_shapes(solid, TopAbs_ShapeEnum.TopAbs_FACE))
            rgb = _shape_color(color_tool, solid)
            if rgb is not None:
                output.append((solid, rgb, "solid_style"))
                continue
            output.append((solid, root_rgb, "root_style"))
    del _document_keepalive
    return _SolidReading(
        solids=tuple(output),
        covers_every_face=bool(output) and solid_faces == root_faces,
    )


def step_display_scene(step_path: str) -> DisplayScene:
    """Return one shaded scene for a STEP file, coloured by the file where it can be.

    ``color_source`` is the point of this return type.  ``"none"`` states that
    the file carries no presentation entities at all, which is a fact about the
    input and not a rendering failure, and it is what stops a downstream prompt
    from claiming that appearance decides anything in a grey render.
    """

    reading = _colored_solids(step_path)
    if reading.covers_every_face and any(
        rgb is not None for _shape, rgb, _evidence in reading.solids
    ):
        return DisplayScene(
            shapes=tuple(
                (cq.Shape.cast(solid), rgb if rgb is not None else FALLBACK_DISPLAY_RGB)
                for solid, rgb, _evidence in reading.solids
            ),
            color_source="step_presentation",
        )
    assembly_shapes = _assembly_scene(step_path)
    if assembly_shapes is not None:
        return assembly_shapes
    imported = cq.importers.importStep(step_path).val()
    if not isinstance(imported, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(imported).__name__}")
    return DisplayScene(
        shapes=((imported, FALLBACK_DISPLAY_RGB),),
        color_source="none",
    )


def _assembly_scene(step_path: str) -> DisplayScene | None:
    """The historical assembly path, kept for files whose colour lives in structure.

    It raises ``ValueError`` on every single-level source -- which is most of
    them -- so it can no longer be the only path, but a genuine assembly whose
    components are coloured at the instance level is still read here.
    """

    try:
        assembly = cq.Assembly.load(step_path, importType="STEP")
    except ValueError:
        return None
    shapes: list[tuple[cq.Shape, Vector3]] = []
    colored = False
    for _name, child in assembly.traverse():
        if not isinstance(child.obj, cq.Shape):
            continue
        colored = colored or child.color is not None
        shapes.append((child.obj.moved(child.loc), _rgb(child.color)))
    if not shapes and isinstance(assembly.obj, cq.Shape):
        colored = assembly.color is not None
        shapes.append((assembly.obj.moved(assembly.loc), _rgb(assembly.color)))
    if not shapes:
        return None
    return DisplayScene(
        shapes=tuple(shapes),
        color_source="step_assembly" if colored else "none",
    )


def _rgb(color: Any) -> Vector3:
    if color is None:
        return FALLBACK_DISPLAY_RGB
    rgba = color.toTuple()
    return (
        round(float(rgba[0]), COLOR_DECIMALS),
        round(float(rgba[1]), COLOR_DECIMALS),
        round(float(rgba[2]), COLOR_DECIMALS),
    )


@lru_cache(maxsize=16)
def source_color_source(source_path: str, source_sha256: str) -> ColorSource:
    """Where the shading colour of this source's renders comes from, if anywhere.

    Cheaper than :func:`step_display_scene` because it never builds the shapes,
    and cached by content hash exactly as the observer's geometry cache is.  The
    point of publishing it separately is that a prompt has to be able to say
    "these images carry no colour" without rendering anything.
    """

    del source_sha256
    reading = _colored_solids(source_path)
    if reading.covers_every_face and any(
        rgb is not None for _solid, rgb, _evidence in reading.solids
    ):
        return "step_presentation"
    scene = _assembly_scene(source_path)
    return scene.color_source if scene is not None else "none"


@lru_cache(maxsize=16)
def source_solid_appearance(
    source_path: str,
    source_sha256: str,
) -> SourceAppearance:
    """Colour every solid of one source and key it by its existing handle.

    ``source_sha256`` never enters the computation; it is the cache key that
    makes a changed file a different observation, exactly as the observer's own
    geometry cache is keyed.

    The match is by handle preimage, not by index: a solid read through the XCAF
    document is paired with the handle whose ``_raw_feature`` payload it equals.
    A payload that two solids share, or that the two readers disagree on, yields
    no colour for those solids rather than a guessed one.
    """

    records = _colored_solids(source_path).solids
    if not records:
        return SourceAppearance(
            source_sha256=source_sha256,
            carries_color=False,
            reason="The STEP file could not be read through its presentation entities.",
        )
    imported = cq.importers.importStep(source_path).val()
    if not isinstance(imported, cq.Shape):
        raise TypeError(f"Expected CadQuery Shape, got {type(imported).__name__}")
    handles_by_signature: dict[str, list[str]] = {}
    for handle, payload, _shape in _shape_records("solid", list(imported.Solids())):
        handles_by_signature.setdefault(_signature(payload), []).append(handle)
    colors_by_signature: dict[str, list[tuple[Vector3, ColorEvidence]]] = {}
    for solid, rgb, evidence in records:
        if rgb is None:
            continue
        signature = _signature(_raw_feature("solid", cq.Shape.cast(solid)))
        colors_by_signature.setdefault(signature, []).append((rgb, evidence))
    appearances: list[SolidAppearance] = []
    for signature, handles in handles_by_signature.items():
        colors = colors_by_signature.get(signature, [])
        if len(colors) != len(handles) or len({rgb for rgb, _ in colors}) != 1:
            continue
        linear, evidence = colors[0]
        rgb = display_rgb(linear)
        appearances.extend(
            SolidAppearance(
                handle=handle,
                rgb=rgb,
                color_name=color_name(rgb),
                evidence=evidence,
            )
            for handle in handles
        )
    appearances.sort(key=lambda item: item.handle)
    total = sum(len(handles) for handles in handles_by_signature.values())
    if not appearances:
        return SourceAppearance(
            source_sha256=source_sha256,
            carries_color=False,
            reason=(
                f"None of the {total} source solids carries a STEP colour that can be "
                "matched to a source handle."
            ),
        )
    return SourceAppearance(
        source_sha256=source_sha256,
        carries_color=True,
        reason=(f"{len(appearances)} of {total} source solids carry a STEP colour."),
        solids=tuple(appearances),
    )


def _signature(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def snapshot_appearance(snapshot: SceneSnapshot) -> SourceAppearance:
    """Appearance for the source a snapshot was taken from."""

    return source_solid_appearance(snapshot.source_path, snapshot.source_sha256)


def owner_color_names(
    feature: GeometricFeature,
    appearance: SourceAppearance,
) -> tuple[str, ...]:
    """Colour names of the solids a feature belongs to, deduplicated and ordered.

    A solid answers for itself; a face or an edge answers with the colour of
    every solid that owns it, which is how a face-kind candidate group inherits
    "black" from the black lever it lies on.
    """

    by_handle = appearance.by_handle
    handles = (
        (feature.handle,) if feature.kind == "solid" else feature.owner_solid_handles
    )
    names: list[str] = []
    for handle in handles:
        item = by_handle.get(handle)
        if item is not None and item.color_name not in names:
            names.append(item.color_name)
    return tuple(sorted(names))


def group_color_names(
    member_handles: Sequence[str],
    features: dict[str, GeometricFeature],
    appearance: SourceAppearance,
) -> tuple[str, ...]:
    """Every colour name the members of one candidate group sit on."""

    names: list[str] = []
    for handle in member_handles:
        feature = features.get(handle)
        if feature is None:
            continue
        for name in owner_color_names(feature, appearance):
            if name not in names:
                names.append(name)
    return tuple(sorted(names))


def srgb_0_255(rgb: Vector3) -> tuple[int, int, int]:
    """The 0..255 sRGB triple a human reads off a colour picker."""

    channels = tuple(max(0, min(255, round(channel * 255.0))) for channel in rgb)
    return (channels[0], channels[1], channels[2])


def appearance_payload(
    appearance: SourceAppearance,
    solid_reference_by_handle: dict[str, str],
    *,
    limit: int = PLANNER_APPEARANCE_LIMIT,
) -> list[dict[str, JsonValue]]:
    """Rank colour groups by member count and publish them without handles."""

    grouped: dict[tuple[str, Vector3], list[str]] = {}
    for item in appearance.solids:
        reference = solid_reference_by_handle.get(item.handle)
        if reference is None:
            continue
        grouped.setdefault((item.color_name, item.rgb), []).append(reference)
    ranked = sorted(
        grouped.items(),
        key=lambda entry: (-len(entry[1]), entry[0][0], entry[0][1]),
    )
    return [
        {
            "color_name": name,
            "srgb_0_255": list(srgb_0_255(rgb)),
            "solid_count": len(references),
            "source_refs": sorted(references),
        }
        for (name, rgb), references in ranked[:limit]
    ]


def distinct_color_names(appearance: SourceAppearance) -> tuple[str, ...]:
    """Colour names present in one source, most frequent first."""

    counts: dict[str, int] = {}
    for item in appearance.solids:
        counts[item.color_name] = counts.get(item.color_name, 0) + 1
    return tuple(
        name for name, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    )

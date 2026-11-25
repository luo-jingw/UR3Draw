"""A stroke program composed from variants of one glyph's program: per glyph stroke, the program strokes of the variant
chosen for it.

`ProgramComposer.compose(variants, choice, note)` -> `ComposedProgram`: the program (author "agent", note `note`) and
per program stroke its source, the variant label and the index of the program stroke in that variant:
- `variants`: `ProgramVariant(label, program)` with distinct labels, all of one font, character and em box size
  (`size_mm`) and with equal `ProgramMotion`, since the air moves and the contact landing of every stroke follow the
  program's motion;
- `choice`: glyph stroke (0-based) -> variant label, naming exactly the glyph strokes the variants write; the chosen
  variant must write that glyph stroke.
The composed program writes the glyph strokes in increasing order (the glyph's stroke order); for each it takes every
program stroke of the chosen variant that writes it, in that variant's order. Every variant must write its program
strokes in non-decreasing glyph stroke order (`ValueError` otherwise), so a composition keeps each variant's order.

Air between strokes. Every stroke of a variant must have auto air (`ValueError` otherwise): the compiler adds the
travel at lift height from the previous stroke's lift-off to above the stroke's first target, the approach and the
touch-down hold, and the lift-off after it (`ProgramCompiler`), so strokes of different variants join without rows of
their own. An explicit-air stroke holds the air rows its own predecessor needs and is not composed. A contact stroke's
touch-down depends on the deflection kept from the stroke before it (`ProgramCompiler`: the touch-down at
c_0 - r u and the swing to the lead), which the compiler predicts from the composed program's previous stroke; the
touch-down and swing rows of a composed stroke can therefore differ from those in its own variant, and so can the
real bristles at touch-down. Its keypoints, and the rows from its plunge on, are the variant's.
"""

from dataclasses import dataclass

from ur3_draw.brush_planning.stroke_program import GlyphProgram, StrokeProgram


@dataclass(frozen=True)
class ProgramVariant:
    label: str
    program: GlyphProgram


@dataclass(frozen=True)
class ComposedProgram:
    program: GlyphProgram
    sources: tuple[tuple[str, int], ...]  # per program stroke: (variant label, program stroke index in the variant)


class ProgramComposer:
    @staticmethod
    def compose(variants: tuple[ProgramVariant, ...], choice: dict[int, str], note: str) -> ComposedProgram:
        if not variants:
            raise ValueError("no variants")
        by_label = {v.label: v.program for v in variants}
        if len(by_label) != len(variants):
            raise ValueError(f"variant labels {[v.label for v in variants]} are not distinct")
        first = variants[0].program
        for v in variants:
            p = v.program
            if (p.font, p.char, p.size_mm) != (first.font, first.char, first.size_mm):
                raise ValueError(f"variant {v.label}: {p.font} {p.char} {p.size_mm} mm, expected {first.font} "
                                 f"{first.char} {first.size_mm} mm")
            if p.motion != first.motion:
                raise ValueError(f"variant {v.label}: motion {p.motion} differs from {first.motion}")
            explicit = [n for n, s in enumerate(p.strokes) if s.air != "auto"]
            if explicit:
                raise ValueError(f"variant {v.label}: program strokes {explicit} have explicit air")
            order = [s.stroke for s in p.strokes]
            if order != sorted(order):
                raise ValueError(f"variant {v.label}: glyph strokes written in the order {order}")
        written = sorted({s.stroke for v in variants for s in v.program.strokes})
        if sorted(choice) != written:
            raise ValueError(f"the choice names glyph strokes {sorted(choice)}, the variants write {written}")
        strokes: list[StrokeProgram] = []
        sources: list[tuple[str, int]] = []
        for stroke in written:
            label = choice[stroke]
            if label not in by_label:
                raise ValueError(f"glyph stroke {stroke}: no variant {label!r} (variants {sorted(by_label)})")
            chosen = [n for n, s in enumerate(by_label[label].strokes) if s.stroke == stroke]
            if not chosen:
                raise ValueError(f"glyph stroke {stroke}: variant {label!r} does not write it")
            strokes.extend(by_label[label].strokes[n] for n in chosen)
            sources.extend((label, n) for n in chosen)
        return ComposedProgram(program=first.with_strokes(tuple(strokes), "agent", note), sources=tuple(sources))

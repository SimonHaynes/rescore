"""Typeset one local MusicXML page with Verovio's bundled Bravura font."""

from __future__ import annotations

import argparse
from pathlib import Path


def render(
    source,
    *,
    page=1,
    output_dir=Path("output/written/preview"),
    png=True,
    png_width=1500,
    page_width=2500,
    page_height=4200,
    left_margin=260,
    staff_spacing=14,
):
    import verovio

    source = Path(source)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{source.stem}-page{page}"
    svg_path = output_dir / f"{stem}.svg"
    png_path = output_dir / f"{stem}.png" if png else None

    resources = Path(verovio.__file__).resolve().parent / "data"
    verovio.setDefaultResourcePath(str(resources))
    toolkit = verovio.toolkit()
    toolkit.setOptions(
        {
            "font": "Bravura",
            "fontFallback": "Bravura",
            "fontText": "Tinos",
            "svgTextAsPaths": True,
            "pageWidth": page_width,
            "pageHeight": page_height,
            "adjustPageHeight": True,
            "systemMaxPerPage": 1,
            "breaks": "auto",
            "spacingStaff": staff_spacing,
            "spacingSystem": 8,
            "pageMarginTop": 70,
            "pageMarginBottom": 70,
            "pageMarginLeft": left_margin,
            "pageMarginRight": 100,
            "scale": 100,
        }
    )
    if not toolkit.loadFile(str(source)):
        raise ValueError(f"Verovio could not load {source}")
    pages = toolkit.getPageCount()
    if not 1 <= page <= pages:
        raise ValueError(f"Page {page} is outside the score's 1..{pages} range")
    warnings = toolkit.getLog() or ""
    svg_path.write_text(toolkit.renderToSVG(page), encoding="utf-8")
    if png_path is not None:
        try:
            import cairosvg
        except ImportError as exc:
            raise RuntimeError(
                "PNG output needs cairosvg; pass --no-png for SVG only"
            ) from exc
        cairosvg.svg2png(
            url=str(svg_path),
            write_to=str(png_path),
            output_width=png_width,
            background_color="#ffffff",
        )
    return {
        "pages": pages,
        "warnings": warnings,
        "svg": svg_path,
        "png": png_path,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("musicxml", type=Path)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/written/preview")
    )
    parser.add_argument("--png-width", type=int, default=1500)
    parser.add_argument("--page-width", type=int, default=2500)
    parser.add_argument("--page-height", type=int, default=4200)
    parser.add_argument("--left-margin", type=int, default=260)
    parser.add_argument("--staff-spacing", type=int, default=14)
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args(argv)
    result = render(
        args.musicxml,
        page=args.page,
        output_dir=args.output_dir,
        png=not args.no_png,
        png_width=args.png_width,
        page_width=args.page_width,
        page_height=args.page_height,
        left_margin=args.left_margin,
        staff_spacing=args.staff_spacing,
    )
    print(f"pages: {result['pages']}")
    print(f"warnings: {result['warnings'] or '(none)'}")
    print(f"svg: {result['svg']} ({result['svg'].stat().st_size} bytes)")
    if result["png"]:
        print(f"png: {result['png']} ({result['png'].stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

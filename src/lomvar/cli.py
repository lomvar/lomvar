"""Command line interface: audit, scan, sample, pricing.

Heavy modules are imported inside the command functions so ``--version`` works even if a
module is missing. Exit codes: 0 ok, 1 bad input or usage, 2 no calls parsed, 3 --fail-over
exceeded by the optimistic savings.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path

from lomvar import __version__
from lomvar.ingest.detect_format import FORMATS as _INGEST_FORMATS  # ingest is stdlib-only

EXIT_OK, EXIT_BAD_INPUT, EXIT_NO_CALLS, EXIT_FAIL_OVER = 0, 1, 2, 3
FORMATS = ["auto", *_INGEST_FORMATS]


class _Parser(argparse.ArgumentParser):
    """ArgumentParser whose usage errors exit with code 1, as the contract requires."""

    def error(self, message: str):  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(EXIT_BAD_INPUT, f"{self.prog}: error: {message}\n")


def _err(message: str) -> None:
    print(f"lomvar: {message}", file=sys.stderr)


def _use_color(args: argparse.Namespace) -> bool:
    if getattr(args, "no_color", False) or os.environ.get("NO_COLOR"):
        return False
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _write(path: str, text: str) -> None:
    p = Path(path)
    if p.parent and not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _load_pricing(path: str | None):
    from lomvar.pricing import PricingTable

    return PricingTable.load(path)


def _build_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="lomvar",
        description="Find where your LLM bill goes and what to cut. Local, private, offline.",
    )
    p.add_argument("--version", action="version", version=f"lomvar {__version__}")
    sub = p.add_subparsers(dest="command", parser_class=_Parser)

    a = sub.add_parser("audit", help="audit LLM usage logs and write an HTML report")
    a.add_argument(
        "paths", nargs="+", metavar="PATH", help="usage log files or folders (JSONL, JSON or CSV)"
    )
    a.add_argument("--format", choices=FORMATS, default="auto", help="log format (default auto)")
    a.add_argument("--pricing", metavar="FILE", help="pricing JSON (default: packaged table)")
    a.add_argument("--out", default="lomvar-report.html", help="HTML report path")
    a.add_argument("--json", metavar="FILE", help="also write the result as JSON")
    a.add_argument("--md", metavar="FILE", help="also write a Markdown report")
    a.add_argument("--min-savings", type=float, default=1.0, metavar="USD",
                   help="hide findings below this $/month (default 1.0)")
    a.add_argument("--fail-over", type=float, default=None, metavar="USD",
                   help="exit 3 if optimistic monthly savings exceed this (for CI)")
    a.add_argument("--no-color", action="store_true", help="disable colour")
    a.add_argument("--quiet", action="store_true", help="no terminal summary")

    s = sub.add_parser("scan", help="statically scan a repo for LLM call-sites")
    s.add_argument("path", metavar="PATH")
    s.add_argument("--md", metavar="FILE", help="write a Markdown report")
    s.add_argument("--json", metavar="FILE", help="write the result as JSON")
    s.add_argument("--pricing", metavar="FILE")
    s.add_argument("--no-color", action="store_true")

    g = sub.add_parser("sample", help="write a fictional sample usage log")
    g.add_argument("--out", default="lomvar-sample.jsonl")
    g.add_argument("--days", type=int, default=14)
    g.add_argument("--seed", type=int, default=7)

    r = sub.add_parser("pricing", help="show the pricing table in use")
    r.add_argument("--pricing", metavar="FILE")
    return p


def _cmd_audit(args: argparse.Namespace) -> int:
    for path in args.paths:
        if not Path(path).exists():
            _err(f"file not found: {path}")
            return EXIT_BAD_INPUT
    from lomvar.analyze import MixedGranularityError, run_audit
    from lomvar.ingest import load_calls
    from lomvar.report.html import render_html
    from lomvar.report.json_out import to_json
    from lomvar.report.markdown import render_markdown
    from lomvar.report.terminal import render_terminal

    try:
        pricing = _load_pricing(args.pricing)
    except (OSError, ValueError) as exc:
        _err(f"could not load pricing: {exc}")
        return EXIT_BAD_INPUT
    try:
        calls, warnings = load_calls(list(args.paths), args.format)
    except (OSError, ValueError) as exc:
        _err(f"could not read input: {exc}")
        return EXIT_BAD_INPUT
    if not args.quiet:
        for w in warnings:
            print(f"warning: {w}", file=sys.stderr)
    if not calls:
        _err("no calls could be parsed from the input. Check --format and docs/log-format.md.")
        return EXIT_NO_CALLS

    try:
        result = run_audit(calls, pricing)
    except MixedGranularityError as exc:
        _err(str(exc))
        return EXIT_BAD_INPUT
    shown = [f for f in result.findings if f.est_monthly_savings_usd >= args.min_savings]
    hidden = len(result.findings) - len(shown)
    if hidden:
        note = (f"{hidden} finding{'s' if hidden != 1 else ''} under ${args.min_savings:g}/month "
                "hidden (change with --min-savings). Savings totals still include them.")
        result = dataclasses.replace(result, findings=shown, warnings=[*result.warnings, note])

    try:
        _write(args.out, render_html(result))
        if args.json:
            _write(args.json, to_json(result))
        if args.md:
            _write(args.md, render_markdown(result))
    except OSError as exc:
        _err(f"could not write output: {exc}")
        return EXIT_BAD_INPUT

    if not args.quiet:
        print(render_terminal(result, _use_color(args)), end="")
        print(f"HTML report: {args.out}")
        if args.json:
            print(f"JSON: {args.json}")
        if args.md:
            print(f"Markdown: {args.md}")
    if args.fail_over is not None and result.savings_optimistic_monthly_usd > args.fail_over:
        _err(f"optimistic savings ${result.savings_optimistic_monthly_usd:,.2f}/month exceed "
             f"--fail-over ${args.fail_over:,.2f}")
        return EXIT_FAIL_OVER
    return EXIT_OK


def _cmd_scan(args: argparse.Namespace) -> int:
    if not Path(args.path).exists():
        _err(f"path not found: {args.path}")
        return EXIT_BAD_INPUT
    import json

    from lomvar.scan import scan_path
    from lomvar.scan.render import render_scan_markdown, render_scan_terminal

    try:
        pricing = _load_pricing(args.pricing)
    except (OSError, ValueError) as exc:
        _err(f"could not load pricing: {exc}")
        return EXIT_BAD_INPUT
    try:
        result = scan_path(args.path, pricing)
    except FileNotFoundError:
        _err(f"path not found: {args.path}")
        return EXIT_BAD_INPUT
    except OSError as exc:
        _err(f"could not scan {args.path}: {exc.__class__.__name__}")
        return EXIT_BAD_INPUT
    text = render_scan_terminal(result, _use_color(args))
    print(text, end="" if text.endswith("\n") else "\n")
    try:
        if args.md:
            _write(args.md, render_scan_markdown(result, pricing))
        if args.json:
            _write(args.json, json.dumps(result.to_dict(), indent=2))
    except OSError as exc:
        _err(f"could not write output: {exc}")
        return EXIT_BAD_INPUT
    return EXIT_OK


def _cmd_sample(args: argparse.Namespace) -> int:
    from lomvar.sample import write_jsonl

    if args.days < 1:
        _err("--days must be at least 1")
        return EXIT_BAD_INPUT
    try:
        n = write_jsonl(args.out, seed=args.seed, days=args.days)
    except OSError as exc:
        _err(f"could not write sample: {exc}")
        return EXIT_BAD_INPUT
    print(f"Wrote {n:,} fictional rows to {args.out}")
    print(f"Next: lomvar audit {args.out}")
    return EXIT_OK


def _cmd_pricing(args: argparse.Namespace) -> int:
    try:
        table = _load_pricing(args.pricing)
    except (OSError, ValueError) as exc:
        _err(f"could not load pricing: {exc}")
        return EXIT_BAD_INPUT

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:g}"

    print(f"Pricing as of {table.as_of} (USD per million tokens)")
    print(
        f"{'model':<22}{'in':>7}{'out':>7}{'cache rd':>10}{'cache wr':>10}{'batch':>7}"
        f"{'verified':>10}  source"
    )
    notes: list[str] = []
    for m in table.models.values():
        priced = m.input_per_mtok is not None and m.output_per_mtok is not None
        batch = "n/a" if m.batch_discount is None else f"-{m.batch_discount:.0%}"
        print(
            f"{m.model:<22}{fmt(m.input_per_mtok):>7}{fmt(m.output_per_mtok):>7}"
            f"{fmt(m.cache_read_per_mtok):>10}{fmt(m.cache_write_per_mtok):>10}{batch:>7}"
            f"{('yes' if m.verified else 'no'):>10}  "
            f"{m.source_url or '-'}" + ("" if priced else "  (unpriced)")
        )
        long = m.long_prompt_prices
        if m.long_prompt_threshold_tokens is not None and long is not None:
            notes.append(
                f"{m.model}: prompts over {m.long_prompt_threshold_tokens:,} input tokens pay "
                f"in {fmt(long.input_per_mtok)}, out {fmt(long.output_per_mtok)}, "
                f"cache rd {fmt(long.cache_read_per_mtok)}, "
                f"cache wr {fmt(long.cache_write_per_mtok)}"
            )
    for note in notes:
        print(note)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_OK
    handlers = {"audit": _cmd_audit, "scan": _cmd_scan, "sample": _cmd_sample,
                "pricing": _cmd_pricing}
    if args.command is None:
        parser.print_help(sys.stderr)
        return EXIT_BAD_INPUT
    try:
        return handlers[args.command](args)
    except ImportError as exc:
        _err(f"a required module is missing: {exc}")
        return EXIT_BAD_INPUT


if __name__ == "__main__":
    sys.exit(main())

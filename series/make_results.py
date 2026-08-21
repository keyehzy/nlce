"""Aggregate every report into RESULTS.md."""
import contextlib
import io

import final_report
import report_neutral


def cap(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            fn()
        except Exception as e:                      # keep partial results
            print("[incomplete: %s]" % e)
    return buf.getvalue()


def main():
    parts = [cap(final_report.main),
             "\n\n## Neutral (chiral) gap and the chiral Mott window\n\n```\n"
             + cap(report_neutral.main) + "```\n"]
    open("RESULTS.md", "w").write("".join(parts))
    print("wrote RESULTS.md (%d bytes)" % sum(len(p) for p in parts))


if __name__ == "__main__":
    main()

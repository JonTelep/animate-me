from animate_me.doctor import Check, format_report


def test_failed_check_includes_the_fix():
    report = format_report(
        [
            Check(
                "Blender",
                False,
                "not on PATH",
                "Install Blender 4.0 or newer and put it on PATH, or set BLENDER_BIN.",
                True,
            )
        ]
    )
    assert "[fail] Blender: not on PATH" in report
    assert "BLENDER_BIN" in report
    assert "1 required check(s) failed." in report


def test_passing_report_offers_the_next_command():
    report = format_report([Check("ffmpeg", True, "found")])
    assert "[ok] ffmpeg: found" in report
    assert "All required checks passed." in report
    assert "animate-me fetch-sample" in report

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cloudrenderkit.stitcher import (
    StitchConfig,
    _collect_stepped_frames,
    build_audio_filter,
    build_ffmpeg_mux_cmd,
    build_loudnorm_measure_cmd,
    parse_loudnorm_stats,
    probe_video,
    stitch_sequence,
)


class TestStitcher(unittest.TestCase):
    def test_build_ffmpeg_command_with_two_pass_loudnorm(self) -> None:
        cfg = StitchConfig(
            frames_dir=Path("frames"),
            output_mp4=Path("out/final.mp4"),
            fps=30.0,
            audio_path=Path("audio/mix.wav"),
            target_lufs=-14.0,
            crf=16,
        )
        measure_cmd = build_loudnorm_measure_cmd(cfg)
        self.assertIn("print_format=json", " ".join(measure_cmd))

        sample_stderr = (
            "[Parsed_loudnorm_0 @ 0x1]\n"
            + json.dumps(
                {
                    "input_i": "-18.42",
                    "input_tp": "-2.10",
                    "input_lra": "6.30",
                    "input_thresh": "-28.80",
                    "target_offset": "0.12",
                }
            )
        )
        stats = parse_loudnorm_stats(sample_stderr)
        self.assertIsNotNone(stats)
        af = build_audio_filter(cfg, stats)
        self.assertIn("measured_I=-18.42", af)
        self.assertIn("linear=true", af)

        cmd = build_ffmpeg_mux_cmd(cfg, loudnorm_stats=stats)
        joined = " ".join(cmd)
        self.assertIn("-c:v libx264", joined)
        self.assertIn("-crf 16", joined)
        self.assertIn("-pix_fmt yuv420p", joined)
        self.assertIn("-movflags +faststart", joined)
        self.assertIn("-c:a aac", joined)
        self.assertIn("-shortest", joined)

    def test_parse_loudnorm_rejects_silent_inf_and_nan(self) -> None:
        silent_stderr = json.dumps(
            {
                "input_i": "-inf",
                "input_tp": "-inf",
                "input_lra": "0.00",
                "input_thresh": "-70.00",
                "target_offset": "inf",
            }
        )
        self.assertIsNone(parse_loudnorm_stats(silent_stderr))

        bare_nan = '{"input_i": NaN, "input_tp": "-1.0", "input_lra": "1.0", "input_thresh": "-20.0", "target_offset": "0.0"}'
        self.assertIsNone(parse_loudnorm_stats(bare_nan))

        cfg = StitchConfig(frames_dir=Path("frames"), output_mp4=Path("out.mp4"), audio_path=Path("a.wav"))
        af = build_audio_filter(cfg, {"input_i": "-inf", "input_tp": "-inf", "input_lra": "0", "input_thresh": "-70", "target_offset": "inf"})
        self.assertNotIn("measured_I=", af)

    def test_fps_precision_start_number_and_audio_start(self) -> None:
        ntsc_fps = 30000 / 1001
        cfg = StitchConfig(
            frames_dir=Path("frames"),
            output_mp4=Path("out.mp4"),
            fps=ntsc_fps,
            start_number=0,
            audio_path=Path("audio/mix.wav"),
            audio_start=30.5,
        )
        cmd = build_ffmpeg_mux_cmd(cfg)
        self.assertIn("29.97002997", cmd[cmd.index("-framerate") + 1])
        self.assertEqual(cmd[cmd.index("-start_number") + 1], "0")
        ss_idx = cmd.index("-ss")
        self.assertEqual(cmd[ss_idx + 1], "30.5")
        self.assertEqual(cmd[ss_idx + 2], "-i")

        mcmd = build_loudnorm_measure_cmd(cfg)
        self.assertIn("-ss", mcmd)

    def test_frame_step_collect_and_stitch_concat_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frames = tmp_path / "frames"
            frames.mkdir()
            for n in (1, 2, 3, 5):
                (frames / f"frame_{n:04d}.png").write_bytes(b"png")

            cfg = StitchConfig(
                frames_dir=frames,
                output_mp4=tmp_path / "out.mp4",
                fps=30.0,
                start_number=1,
                frame_step=2,
            )
            collected = _collect_stepped_frames(cfg)
            self.assertEqual([p.name for p in collected], ["frame_0001.png", "frame_0003.png", "frame_0005.png"])

            dry = stitch_sequence(cfg, ffmpeg_bin="ffmpeg", dry_run=True)
            self.assertIn("-f", dry.command)
            self.assertIn("concat", dry.command)
            self.assertEqual(dry.command[dry.command.index("-r") + 1], "15")

            # Fake ffmpeg binary using an existing file path to exercise real concat creation & cleanup
            fake_ffmpeg = str(Path(__file__).resolve())
            seen_cmds: list[list[str]] = []

            def fake_run(cmd: list[str], **kwargs):
                seen_cmds.append(cmd)
                self.assertEqual(kwargs.get("encoding"), "utf-8")
                self.assertEqual(kwargs.get("errors"), "replace")
                concat_path = Path(cmd[cmd.index("-i") + 1])
                self.assertTrue(concat_path.is_file())
                lines = concat_path.read_text(encoding="utf-8").splitlines()
                # 3 frames * 2 lines + repeated last frame line
                self.assertEqual(len(lines), 7)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch("cloudrenderkit.stitcher.subprocess.run", side_effect=fake_run):
                res = stitch_sequence(cfg, ffmpeg_bin=fake_ffmpeg, run_probe=False)
            self.assertEqual(len(seen_cmds), 1)
            concat_used = Path(res.command[res.command.index("-i") + 1])
            self.assertFalse(concat_used.exists())

    def test_stitch_retries_with_legacy_vsync_on_old_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frames = tmp_path / "frames"
            frames.mkdir()
            for n in (1, 3):
                (frames / f"frame_{n:04d}.png").write_bytes(b"png")

            cfg = StitchConfig(
                frames_dir=frames,
                output_mp4=tmp_path / "out.mp4",
                fps=30.0,
                start_number=1,
                frame_step=2,
            )
            fake_ffmpeg = str(Path(__file__).resolve())
            responses = [
                subprocess.CompletedProcess(
                    [fake_ffmpeg], 1, "", "Unrecognized option 'fps_mode'.\nError splitting the argument list"
                ),
                subprocess.CompletedProcess([fake_ffmpeg], 0, "", ""),
            ]
            with mock.patch("cloudrenderkit.stitcher.subprocess.run", side_effect=responses) as mocked:
                res = stitch_sequence(cfg, ffmpeg_bin=fake_ffmpeg, run_probe=False)
            self.assertEqual(mocked.call_count, 2)
            first_cmd = mocked.call_args_list[0].args[0]
            second_cmd = mocked.call_args_list[1].args[0]
            self.assertIn("-fps_mode", first_cmd)
            self.assertNotIn("-fps_mode", second_cmd)
            self.assertEqual(second_cmd[second_cmd.index("-vsync") + 1], "cfr")
            self.assertIn("-vsync", res.command)
            self.assertTrue(any("-vsync" in w for w in res.warnings))

    def test_probe_video_handles_na_fields_and_utf8(self) -> None:
        fake_probe = str(Path(__file__).resolve())
        payload = {
            "format": {"size": "1234", "duration": "N/A", "bit_rate": None},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30/1",
                    "nb_frames": "N/A",
                }
            ],
        }
        proc = subprocess.CompletedProcess([fake_probe], 0, json.dumps(payload), "")
        with mock.patch("cloudrenderkit.stitcher.subprocess.run", return_value=proc) as mocked:
            report = probe_video(Path("out.mp4"), ffprobe_bin=fake_probe)
        self.assertEqual(mocked.call_args.kwargs.get("encoding"), "utf-8")
        self.assertEqual(mocked.call_args.kwargs.get("errors"), "replace")
        self.assertEqual(report["size_bytes"], 1234)
        self.assertEqual(report["duration_sec"], 0.0)
        self.assertEqual(report["bit_rate"], 0)
        self.assertTrue(report["delivery_ok"])


if __name__ == "__main__":
    unittest.main()

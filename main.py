#!/usr/bin/env python3
"""
hls_monitor.py

Monitor an HLS playlist URL and print useful live stats:
- manifest fetch latency + age
- targetduration, version, media-sequence
- playlist window duration + segment count
- newest segment duration + rolling min/max/avg duration
- estimated bitrate (kbps) using HEAD Content-Length / EXTINF duration (best-effort)
- segment availability checks (HEAD) and 404 streaks
- detects stalls (media-sequence not advancing)

Usage:
  python hls_monitor.py "https://example.com/stream.m3u8" --interval 2 --head 6 --history 180
"""

from __future__ import annotations

import argparse
import sys
import time
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests


@dataclass
class Segment:
    uri: str
    duration: float
    program_date_time: Optional[str] = None  # raw string if present


@dataclass
class Variant:
    uri: str
    bandwidth: Optional[int] = None
    avg_bandwidth: Optional[int] = None
    resolution: Optional[str] = None
    frame_rate: Optional[float] = None
    codecs: Optional[str] = None


@dataclass
class PlaylistSnapshot:
    fetched_at: float
    http_status: int
    fetch_ms: float
    text_len: int
    target_duration: Optional[int]
    version: Optional[int]
    media_sequence: Optional[int]
    discontinuity_count: int
    is_endlist: bool
    segments: List[Segment]
    variants: List[Variant]


def _now() -> float:
    return time.time()


def _parse_attribute_list(value: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for part in value.split(","):
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip().upper()
        val = val.strip()
        if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
            val = val[1:-1]
        attrs[key] = val
    return attrs


def parse_m3u8(
    text: str, base_url: str
) -> Tuple[Optional[int], Optional[int], Optional[int], int, bool, List[Segment], List[Variant]]:
    target_duration = None
    version = None
    media_sequence = None
    discontinuity_count = 0
    is_endlist = False

    segments: List[Segment] = []
    variants: List[Variant] = []
    pending_duration: Optional[float] = None
    pending_pdt: Optional[str] = None
    pending_stream_inf: Optional[Dict[str, str]] = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("#EXT-X-TARGETDURATION:"):
            try:
                target_duration = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue

        if line.startswith("#EXT-X-VERSION:"):
            try:
                version = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue

        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            try:
                media_sequence = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue

        if line.startswith("#EXT-X-DISCONTINUITY"):
            discontinuity_count += 1
            continue

        if line.startswith("#EXT-X-ENDLIST"):
            is_endlist = True
            continue

        if line.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
            pending_pdt = line.split(":", 1)[1].strip()
            continue

        if line.startswith("#EXTINF:"):
            # format: #EXTINF:5.233000,
            val = line.split(":", 1)[1]
            if "," in val:
                val = val.split(",", 1)[0]
            try:
                pending_duration = float(val.strip())
            except ValueError:
                pending_duration = None
            continue

        if line.startswith("#EXT-X-STREAM-INF:"):
            pending_stream_inf = _parse_attribute_list(line.split(":", 1)[1])
            continue

        if line.startswith("#"):
            # ignore other tags
            continue

        # URI line (segment or nested playlist)
        if pending_stream_inf is not None:
            abs_uri = urljoin(base_url, line)
            attrs = pending_stream_inf
            pending_stream_inf = None
            try:
                bandwidth = int(attrs.get("BANDWIDTH", "")) if "BANDWIDTH" in attrs else None
            except ValueError:
                bandwidth = None
            try:
                avg_bw = int(attrs.get("AVERAGE-BANDWIDTH", "")) if "AVERAGE-BANDWIDTH" in attrs else None
            except ValueError:
                avg_bw = None
            try:
                frame_rate = float(attrs.get("FRAME-RATE", "")) if "FRAME-RATE" in attrs else None
            except ValueError:
                frame_rate = None
            variants.append(
                Variant(
                    uri=abs_uri,
                    bandwidth=bandwidth,
                    avg_bandwidth=avg_bw,
                    resolution=attrs.get("RESOLUTION"),
                    frame_rate=frame_rate,
                    codecs=attrs.get("CODECS"),
                )
            )
            continue

        if pending_duration is not None:
            abs_uri = urljoin(base_url, line)
            segments.append(Segment(uri=abs_uri, duration=pending_duration, program_date_time=pending_pdt))
            pending_duration = None
            pending_pdt = None
        else:
            # Could be nested playlist; ignore for now.
            pass

    return target_duration, version, media_sequence, discontinuity_count, is_endlist, segments, variants


def describe_variant(variant: Variant, include_uri: bool = False) -> str:
    parts = []
    if variant.bandwidth:
        parts.append(f"{variant.bandwidth / 1000:.0f}kbps")
    elif variant.avg_bandwidth:
        parts.append(f"{variant.avg_bandwidth / 1000:.0f}kbps avg")
    if variant.resolution:
        parts.append(variant.resolution)
    if variant.frame_rate:
        parts.append(f"{variant.frame_rate:.1f}fps")
    if variant.codecs:
        parts.append(variant.codecs)
    if include_uri or not parts:
        parts.append(variant.uri)
    return " ".join(parts)


def select_variant(variants: List[Variant], selector: Optional[str]) -> Optional[Variant]:
    if not variants:
        return None
    if selector:
        query = selector.strip()
        if query.startswith("#"):
            query_idx = query[1:].strip()
            if not query_idx:
                return None
            try:
                idx = int(query_idx)
            except ValueError:
                return None
            if 0 <= idx < len(variants):
                return variants[idx]
            return None

        lowered = query.lower()
        matched: List[Variant] = []
        for var in variants:
            hay_parts = []
            if var.bandwidth is not None:
                hay_parts.append(str(var.bandwidth))
            if var.avg_bandwidth is not None:
                hay_parts.append(str(var.avg_bandwidth))
            if var.resolution:
                hay_parts.append(var.resolution)
            if var.codecs:
                hay_parts.append(var.codecs)
            if var.frame_rate is not None:
                hay_parts.append(f"{var.frame_rate:.1f}")
            tail = var.uri.rsplit("/", 1)[-1]
            hay_parts.append(tail)
            haystack = " ".join(hay_parts).lower()
            if lowered in haystack:
                matched.append(var)
        if matched:
            variants = matched
        else:
            if query.isdigit():
                idx = int(query)
                if 0 <= idx < len(variants):
                    return variants[idx]
            return None

    def _variant_score(var: Variant) -> Tuple[int, int]:
        primary = var.bandwidth or var.avg_bandwidth or 0
        secondary = var.avg_bandwidth or 0
        return primary, secondary

    return max(variants, key=_variant_score)


SEGMENT_SNIFF_BYTES = 188 * 6


def _strip_id3_tag(data: bytes) -> bytes:
    if len(data) < 10 or not data.startswith(b"ID3"):
        return data
    size_bytes = data[6:10]
    size = (
        ((size_bytes[0] & 0x7F) << 21)
        | ((size_bytes[1] & 0x7F) << 14)
        | ((size_bytes[2] & 0x7F) << 7)
        | (size_bytes[3] & 0x7F)
    )
    total = 10 + size
    if total < len(data):
        return data[total:]
    return data[10:]


def _looks_like_mpegts(data: bytes) -> bool:
    view = _strip_id3_tag(data)
    if len(view) < 188 * 2:
        return False
    max_offset = min(188, len(view) - 188)
    for offset in range(max_offset + 1):
        if view[offset] != 0x47:
            continue
        packets = min(5, (len(view) - offset) // 188)
        if packets < 2:
            continue
        for i in range(1, packets):
            if view[offset + 188 * i] != 0x47:
                break
        else:
            return True
    return False


def _looks_like_isobmff(data: bytes) -> bool:
    if len(data) < 12:
        return False
    if b"ftyp" in data[:64]:
        return True
    box = data[4:8]
    return box in {b"moof", b"mdat", b"moov"}


def sniff_segment_format(data: bytes) -> Optional[str]:
    if _looks_like_mpegts(data):
        return "mpegts"
    if _looks_like_isobmff(data):
        return "isobmff"
    return None


def validate_segment_bytes(data: bytes) -> Tuple[Optional[bool], str]:
    fmt = sniff_segment_format(data)
    if fmt == "mpegts":
        return True, "mpegts"
    if fmt == "isobmff":
        return True, "isobmff"
    return None, "unknown"


def download_segment_sample(
    session: requests.Session, url: str, timeout: float, max_bytes: int = SEGMENT_SNIFF_BYTES
) -> Tuple[Optional[bool], str]:
    try:
        with session.get(url, timeout=timeout, headers={"Cache-Control": "no-cache"}, stream=True) as r:
            if r.status_code >= 400:
                return False, f"http{r.status_code}"
            data = bytearray()
            for chunk in r.iter_content(chunk_size=4096):
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) >= max_bytes:
                    break
            if not data:
                return False, "empty"
            return validate_segment_bytes(bytes(data))
    except requests.RequestException as exc:
        return False, exc.__class__.__name__


def parse_program_date_time(value: str) -> Optional[float]:
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        elif len(value) >= 5 and (value[-5] in "+-") and value[-3] != ":":
            # Handle offsets like +0000 (no colon) by inserting one for fromisoformat
            value = value[:-2] + ":" + value[-2:]
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def fetch_playlist(session: requests.Session, url: str, timeout: float) -> PlaylistSnapshot:
    t0 = _now()
    try:
        r = session.get(url, timeout=timeout, headers={"Cache-Control": "no-cache"})
        fetch_ms = (_now() - t0) * 1000.0
        base_url = r.url  # final URL after redirects
        td, ver, seq, disc, endlist, segs, variants = parse_m3u8(r.text, base_url)
        return PlaylistSnapshot(
            fetched_at=_now(),
            http_status=r.status_code,
            fetch_ms=fetch_ms,
            text_len=len(r.text.encode("utf-8", errors="ignore")),
            target_duration=td,
            version=ver,
            media_sequence=seq,
            discontinuity_count=disc,
            is_endlist=endlist,
            segments=segs,
            variants=variants,
        )
    except requests.RequestException as e:
        fetch_ms = (_now() - t0) * 1000.0
        return PlaylistSnapshot(
            fetched_at=_now(),
            http_status=0,
            fetch_ms=fetch_ms,
            text_len=0,
            target_duration=None,
            version=None,
            media_sequence=None,
            discontinuity_count=0,
            is_endlist=False,
            segments=[],
            variants=[],
        )


def head_content_length(session: requests.Session, url: str, timeout: float) -> Optional[int]:
    try:
        r = session.head(url, timeout=timeout, allow_redirects=True, headers={"Cache-Control": "no-cache"})
        if r.status_code >= 400:
            return None
        cl = r.headers.get("Content-Length")
        if cl is None:
            return None
        return int(cl)
    except Exception:
        return None


def format_seconds(x: float) -> str:
    if x < 60:
        return f"{x:.1f}s"
    m = int(x // 60)
    s = x - 60 * m
    return f"{m}m{s:04.1f}s"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("playlist_url", help="HLS media playlist URL (.m3u8)")
    ap.add_argument("--interval", type=float, default=2.0, help="poll interval seconds (default: 2)")
    ap.add_argument("--timeout", type=float, default=8.0, help="HTTP timeout seconds (default: 8)")
    ap.add_argument("--head", type=int, default=5, help="how many newest segments to HEAD-check each poll (default: 5)")
    ap.add_argument("--history", type=int, default=180, help="keep history seconds for rolling stats (default: 180)")
    ap.add_argument("--user-agent", default="hls-monitor/1.0", help="User-Agent header")
    ap.add_argument(
        "--validate-segments",
        action="store_true",
        help="download newest segments and try to catch obvious corruption (extra network)",
    )
    ap.add_argument(
        "--variant",
        help=(
            "when playlist is a master manifest, pick a variant using a resolution/bitrate substring "
            "or #index (default highest bandwidth)"
        ),
    )
    args = ap.parse_args()

    session = requests.Session()
    session.headers.update({"User-Agent": args.user_agent})

    playlist_url = args.playlist_url
    active_variant: Optional[Variant] = None
    last_seq: Optional[int] = None
    last_advance_at: Optional[float] = None
    manifest_fail_streak = 0
    seg_404_streak = 0

    # history buffers
    # store tuples: (timestamp, media_sequence, window_sec, newest_dur, fetch_ms, bitrate_kbps_est)
    hist: List[Tuple[float, Optional[int], float, Optional[float], float, Optional[float]]] = []

    print(f"Monitoring: {args.playlist_url}")
    print("Ctrl+C to stop.\n")

    try:
        while True:
            snap = fetch_playlist(session, playlist_url, args.timeout)

            if snap.variants:
                ts_master = time.strftime("%H:%M:%S", time.localtime(snap.fetched_at))
                print(f"[{ts_master}] Detected master playlist with {len(snap.variants)} variants")
                for idx, var in enumerate(snap.variants):
                    print(f"       [{idx}] {describe_variant(var, include_uri=True)}")

                chosen = select_variant(snap.variants, args.variant)
                if chosen is None:
                    print(
                        "       ERROR: --variant selector did not match any variants. "
                        "Specify an index or substring unique to the rendition you want."
                    )
                    return 2

                active_variant = chosen
                playlist_url = chosen.uri
                print(f"       -> Monitoring variant {describe_variant(chosen)}\n")
                # Immediately loop again to fetch the media playlist for the chosen variant.
                continue

            if snap.http_status != 200 or not snap.segments:
                manifest_fail_streak += 1
            else:
                manifest_fail_streak = 0

            # compute playlist window
            window_sec = sum(s.duration for s in snap.segments) if snap.segments else 0.0
            seg_count = len(snap.segments)

            # sequence advance / stall detection
            advanced = False
            if snap.media_sequence is not None:
                if last_seq is None:
                    last_seq = snap.media_sequence
                    last_advance_at = snap.fetched_at
                elif snap.media_sequence > last_seq:
                    advanced = True
                    last_seq = snap.media_sequence
                    last_advance_at = snap.fetched_at

            stall_for = None
            if last_advance_at is not None:
                stall_for = snap.fetched_at - last_advance_at

            # durations
            newest_dur = snap.segments[-1].duration if snap.segments else None
            durs = [s.duration for s in snap.segments]
            dur_avg = statistics.mean(durs) if durs else None
            dur_min = min(durs) if durs else None
            dur_max = max(durs) if durs else None

            glass_latency = None
            if snap.segments and snap.segments[-1].program_date_time:
                pdt = parse_program_date_time(snap.segments[-1].program_date_time)
                if pdt is not None and snap.segments[-1].duration is not None:
                    glass_latency = snap.fetched_at - (pdt + snap.segments[-1].duration)
                    if glass_latency < 0:
                        glass_latency = 0.0

            # HEAD-check newest N segments to catch 404s
            head_n = max(0, min(args.head, seg_count))
            newest = snap.segments[-head_n:] if head_n else []
            statuses = []
            est_bitrates = []
            any_404 = False
            integrity_results: List[Tuple[str, Optional[bool], str]] = []

            for seg in newest:
                # Best-effort bitrate estimation via Content-Length
                try:
                    r = session.head(seg.uri, timeout=args.timeout, allow_redirects=True, headers={"Cache-Control": "no-cache"})
                    code = r.status_code
                    statuses.append(code)
                    if code == 404:
                        any_404 = True
                    if 200 <= code < 300:
                        cl = r.headers.get("Content-Length")
                        if cl is not None:
                            bytes_len = int(cl)
                            if seg.duration > 0:
                                kbps = (bytes_len * 8.0) / (seg.duration * 1000.0)
                                est_bitrates.append(kbps)
                except Exception:
                    statuses.append(0)

                if args.validate_segments:
                    integrity, detail = download_segment_sample(session, seg.uri, args.timeout)
                    integrity_results.append((seg.uri, integrity, detail))

            if any_404:
                seg_404_streak += 1
            else:
                seg_404_streak = 0

            bitrate_est = statistics.median(est_bitrates) if est_bitrates else None

            # push to history
            hist.append((snap.fetched_at, snap.media_sequence, window_sec, newest_dur, snap.fetch_ms, bitrate_est))
            # prune history
            cutoff = snap.fetched_at - float(args.history)
            while hist and hist[0][0] < cutoff:
                hist.pop(0)

            # rolling stats
            speeds = []
            for i in range(1, len(hist)):
                t0, seq0, *_ = hist[i - 1]
                t1, seq1, *_ = hist[i]
                if seq0 is None or seq1 is None:
                    continue
                if seq1 <= seq0:
                    continue
                dt = t1 - t0
                if dt <= 0:
                    continue
                # seq delta approximates segments advanced; normalize by poll time
                speeds.append((seq1 - seq0) / dt)

            adv_rate = statistics.mean(speeds) if speeds else None  # segments per second
            # convert to "segments per minute" for readability
            adv_per_min = adv_rate * 60.0 if adv_rate is not None else None

            # output
            ts = time.strftime("%H:%M:%S", time.localtime(snap.fetched_at))
            status = snap.http_status
            td = snap.target_duration
            seq = snap.media_sequence

            variant_note = f" variant={describe_variant(active_variant)}" if active_variant else ""

            print(
                f"[{ts}] manifest={status} fetch={snap.fetch_ms:.0f}ms "
                f"len={snap.text_len}B td={td} ver={snap.version} seq={seq} "
                f"segs={seg_count} win={format_seconds(window_sec)} disc={snap.discontinuity_count} "
                f"{'ENDLIST' if snap.is_endlist else 'LIVE'}{variant_note}"
            )

            if dur_avg is not None:
                print(
                    f"       seg_dur newest={newest_dur:.3f}s avg={dur_avg:.3f}s min={dur_min:.3f}s max={dur_max:.3f}s"
                )

            if glass_latency is not None:
                print(
                    f"       glass_latency ~{glass_latency:.1f}s (now vs newest segment PDT)"
                )

            if bitrate_est is not None:
                print(f"       est_bitrate ~{bitrate_est:.0f} kbps (median of last {len(est_bitrates)} HEADs)")

            if statuses:
                # summarize head statuses
                ok = sum(1 for c in statuses if 200 <= c < 300)
                bad = len(statuses) - ok
                uniq = {}
                for c in statuses:
                    uniq[c] = uniq.get(c, 0) + 1
                summary = " ".join(f"{k}:{v}" for k, v in sorted(uniq.items(), key=lambda kv: kv[0]))
                print(f"       head newest={len(statuses)} ok={ok} bad={bad} [{summary}]")

            if integrity_results:
                ok = sum(1 for _, state, _ in integrity_results if state is True)
                bad = sum(1 for _, state, _ in integrity_results if state is False)
                unknown = len(integrity_results) - ok - bad
                detail = " ".join(
                    f"{'OK' if state is True else 'BAD' if state is False else 'UNK'}:{reason}"
                    for _, state, reason in integrity_results
                )
                print(
                    f"       seg_integrity checked={len(integrity_results)} ok={ok} bad={bad} unknown={unknown} [{detail}]"
                )

            if stall_for is not None:
                if stall_for > max(10.0, 2.5 * (td or 4)):
                    print(f"       STALL: media-sequence not advancing for {format_seconds(stall_for)}")
                else:
                    print(f"       seq_adv: {'yes' if advanced else 'no'} stall_for={format_seconds(stall_for)}")

            if adv_per_min is not None:
                print(f"       advance_rate ~{adv_per_min:.1f} seq/min (higher is healthier for live)")

            if manifest_fail_streak:
                print(f"       WARN: manifest fetch failing (streak={manifest_fail_streak})")
            if seg_404_streak:
                print(f"       WARN: segment 404 seen (streak={seg_404_streak})")

            print("")
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())

import codecs
import json
import os
import pty
import re
import select
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRATCH = os.environ.get("ZLLM_RECORD_SCRATCH", os.path.join(ROOT, "scratch"))
OUT_MP4 = os.path.join(SCRATCH, "demo_zephyr_vs_llama_4core.mp4")
OUT_GIF = os.path.join(ROOT, "assets", "demo.gif")

PROMPTS = [
    ("Turn 1", "Explain how a CPU cache works in 3 concise sentences."),
    ("Turn 2", "My favorite number is 42. Reply with OK."),
    ("Turn 3", "What is my favorite number?"),
    ("Turn 4", "Explain RTOS in 2 concise Chinese sentences."),
]

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\x1b[()][A-Za-z0-9]")


def strip_ansi(text):
    text = ANSI_RE.sub("", text)
    text = re.sub(r"\x1b\[?[0-9;?]*", "", text)
    return text.replace("\r", "").replace("\x1b", "")


def read_until_prompt(fd, marker_bytes, timeout_s=45.0):
    t0 = time.monotonic()
    events = []
    buf = bytearray()
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while time.monotonic() - t0 < timeout_s:
        r, _, _ = select.select([fd], [], [], 0.015)
        if fd in r:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            dt = time.monotonic() - t0
            buf.extend(chunk)
            text_piece = dec.decode(chunk, final=False)
            if text_piece:
                events.append((dt, text_piece))
            if marker_bytes in buf:
                break
    tail = dec.decode(b"", final=True)
    if tail:
        events.append((time.monotonic() - t0, tail))
    return events, buf.decode("utf-8", errors="replace")


def write_paced(fd, data, delay=0.001):
    # Pace UART input gently so QEMU PL011 16-byte RX FIFO never overflows
    for i in range(0, len(data), 8):
        os.write(fd, data[i : i + 8])
        time.sleep(delay)


def parse_gen_tps(clean_text):
    m = re.search(r"Generation:\s*([0-9.]+)\s*t/s", clean_text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"decode=\d+ tok \(\d+ steps, [0-9.]+ ms, ([0-9.]+) tok/s\)", clean_text)
    return float(m2.group(1)) if m2 else None


def parse_prompt_tps(clean_text):
    m = re.search(r"Prompt:\s*([0-9.]+)\s*t/s", clean_text)
    return float(m.group(1)) if m else None


def capture_zephyr():
    print("[capture] Starting 4 vCPU ARM64 Zephyr HVF Shell (zLLM)...")
    elf_path = os.environ.get("ZLLM_ELF", os.path.join(ROOT, "build-4t/zephyr/zephyr.elf"))
    model_path = os.environ.get("ZLLM_MODEL", os.path.join(ROOT, "models/qwen3-0.6b-q8_0.asmbin"))
    master_fd, slave_fd = pty.openpty()
    cmd = [os.path.join(ROOT, "scripts/qemu/run_hvf.sh"), elf_path, "4", model_path]
    proc = subprocess.Popen(cmd, stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, close_fds=True)
    os.close(slave_fd)

    rounds = []
    boot_events, boot_txt = read_until_prompt(master_fd, b"uart:~$ ", timeout_s=20.0)
    # Strip early kernel boot lines so the terminal opens cleanly on the zLLM logo
    cleaned_boot = strip_ansi(boot_txt)
    logo_idx = cleaned_boot.find("██")
    if logo_idx != -1:
        line_start = cleaned_boot.rfind("\n", 0, logo_idx)
        cleaned_boot = cleaned_boot[line_start + 1 :] if line_start != -1 else cleaned_boot[logo_idx:]
    cleaned_boot = re.sub(r"uart:~\$.*$", "", cleaned_boot, flags=re.S).rstrip("\n")

    write_paced(master_fd, b"zllm model load\n")
    load_events, load_txt = read_until_prompt(master_fd, b"uart:~$ ", timeout_s=20.0)
    load_dur = load_events[-1][0] if load_events else 0.1

    write_paced(master_fd, b"zllm chat\n")
    chat_events, chat_txt = read_until_prompt(master_fd, b"you> ", timeout_s=15.0)

    combined_boot = [(0.02, cleaned_boot + "\n\nuart:~$ zllm model load\n")]
    for t, s in load_events:
        combined_boot.append((0.05 + t, s))
    chat_off = 0.05 + load_dur + 0.04
    combined_boot.append((chat_off, "zllm chat\n"))
    for t, s in chat_events:
        combined_boot.append((chat_off + t, s))

    rounds.append({
        "label": "Model Load",
        "cmd": "zllm model load",
        "events": combined_boot,
        "duration": combined_boot[-1][0] if combined_boot else 0.2,
        "tps": None,
        "pp_tps": None,
        "raw": cleaned_boot + "\n" + strip_ansi(load_txt) + "\n" + strip_ansi(chat_txt),
    })
    print(f"  [zephyr] Model Load + chat REPL: {rounds[-1]['duration']:.2f}s")

    for label, prompt in PROMPTS:
        time.sleep(0.25)
        write_paced(master_fd, (prompt + "\n").encode("utf-8"))
        events, raw = read_until_prompt(master_fd, b"you> ", timeout_s=35.0)
        clean = strip_ansi(raw)
        tps = parse_gen_tps(clean)
        pp_tps = parse_prompt_tps(clean)
        dur = events[-1][0] if events else 0.1
        rounds.append({
            "label": label,
            "cmd": prompt,
            "events": events,
            "duration": dur,
            "tps": tps,
            "pp_tps": pp_tps,
            "raw": clean,
        })
        print(f"  [zephyr] {label}: {dur:.2f}s | prompt={pp_tps} t/s | gen={tps} t/s")

    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    os.close(master_fd)
    return rounds


def capture_llama_hvf():
    print("[capture] Starting 4 vCPU ARM64 Debian Linux HVF (llama-cli)...")
    master_fd, slave_fd = pty.openpty()
    linux_disk = os.environ.get("LINUX_DISK")
    cmd = [os.path.join(ROOT, "scripts/qemu/run_linux_hvf.sh")]
    if linux_disk:
        cmd.append(linux_disk)
    proc = subprocess.Popen(cmd, stdin=slave_fd, stdout=slave_fd, stderr=slave_fd, close_fds=True)
    os.close(slave_fd)

    # Wait for Debian HVF root shell (autologin directly to root prompt)
    t0 = time.monotonic()
    buf = bytearray()
    while time.monotonic() - t0 < 60.0:
        r, _, _ = select.select([master_fd], [], [], 0.1)
        if master_fd in r:
            chunk = os.read(master_fd, 4096)
            if not chunk:
                break
            buf.extend(chunk)
            if b"linux-hvf:~# " in buf or b"root@localhost:~# " in buf:
                break
    os.write(master_fd, b"dmesg -n 1; export PS1='linux-hvf:~# '\n")
    read_until_prompt(master_fd, b"linux-hvf:~# ", timeout_s=10.0)
    time.sleep(0.4)

    llama_cmd = (
        "/opt/llama/llama-cli -m /opt/models/Qwen3-0.6B-Q8_0.gguf "
        "-t 4 --temp 0 --top-k 1 --repeat-penalty 1.0 -n 128 -rea off --simple-io --no-display-prompt"
    )
    os.write(master_fd, (llama_cmd + "\n").encode("utf-8"))
    boot_events, boot_txt = read_until_prompt(master_fd, b"\n> ", timeout_s=40.0)
    boot_dur = boot_events[-1][0] if boot_events else 1.0

    combined_boot = [(0.0, "linux-hvf:~# llama-cli -m Qwen3-0.6B-Q8_0.gguf -t 4\n")]
    for t, s in boot_events:
        combined_boot.append((t, s))

    rounds = [{
        "label": "Model Load",
        "cmd": llama_cmd,
        "events": combined_boot,
        "duration": boot_dur,
        "tps": None,
        "pp_tps": None,
        "raw": strip_ansi(boot_txt),
    }]
    print(f"  [llama ] Model Load: {boot_dur:.2f}s")

    for label, prompt in PROMPTS:
        time.sleep(0.25)
        os.write(master_fd, (prompt + "\n").encode("utf-8"))
        events, raw = read_until_prompt(master_fd, b"\n> ", timeout_s=35.0)
        clean = strip_ansi(raw)
        tps = parse_gen_tps(clean)
        pp_tps = parse_prompt_tps(clean)
        dur = events[-1][0] if events else 0.1
        rounds.append({
            "label": label,
            "cmd": prompt,
            "events": events,
            "duration": dur,
            "tps": tps,
            "pp_tps": pp_tps,
            "raw": clean,
        })
        print(f"  [llama ] {label}: {dur:.2f}s | prompt={pp_tps} t/s | gen={tps} t/s")

    try:
        os.write(master_fd, b"/exit\n")
        time.sleep(0.3)
        os.write(master_fd, b"poweroff\n")
    except OSError:
        pass
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    os.close(master_fd)
    return rounds


def is_wide_char(ch):
    cp = ord(ch)
    return (
        0x2E80 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0xFE30 <= cp <= 0xFE4F
        or 0xFF00 <= cp <= 0xFFEF
        or 0x3000 <= cp <= 0x303F
    )


def wrap_terminal_lines(text, max_cols):
    lines = []
    for raw_line in text.split("\n"):
        if not raw_line:
            lines.append("")
            continue
        cur = []
        cols = 0
        for ch in raw_line:
            w = 2 if is_wide_char(ch) else 1
            if cols + w > max_cols:
                lines.append("".join(cur))
                cur = [ch]
                cols = w
            else:
                cur.append(ch)
                cols += w
        lines.append("".join(cur))
    return lines


def draw_mixed_line(draw, x, y, line, font_mono, font_cjk, fill, char_w):
    if not any(is_wide_char(ch) for ch in line):
        draw.text((x, y), line, font=font_mono, fill=fill)
        return
    cx = x
    for ch in line:
        if is_wide_char(ch):
            draw.text((cx, y - 1), ch, font=font_cjk, fill=fill)
            cx += char_w * 2
        else:
            draw.text((cx, y), ch, font=font_mono, fill=fill)
            cx += char_w


def build_timeline(z_rounds, l_rounds):
    timeline = []
    cursor = 0.35
    for idx in range(len(z_rounds)):
        zr = z_rounds[idx]
        lr = l_rounds[idx]
        round_dur = max(zr["duration"], lr["duration"])
        pause_after = 1.6 if idx > 0 else 1.1
        timeline.append({
            "idx": idx,
            "label": zr["label"],
            "t_start": cursor,
            "t_end": cursor + round_dur,
            "z_dur": zr["duration"],
            "l_dur": lr["duration"],
            "z_tps": zr["tps"],
            "l_tps": lr["tps"],
            "z_events": zr["events"],
            "l_events": lr["events"],
            "z_cmd": zr["cmd"],
            "l_cmd": lr["cmd"],
        })
        cursor += round_dur + pause_after
    total_dur = cursor + 2.5
    return timeline, total_dur


def clean_round_chunk(chunk_txt, side, item):
    chunk_txt = strip_ansi(chunk_txt)
    chunk_txt = re.sub(r"^\n*(?:\[[0-9;]*m)?", "", chunk_txt)
    if item["idx"] == 0:
        if side == "z":
            chunk_txt = re.sub(r"\n(?:\[[0-9;]*m)?zllm model load\b", "", chunk_txt)
            chunk_txt = re.sub(r"\n(?:\[[0-9;]*m)?zllm chat\b", "", chunk_txt)
            chunk_txt = re.sub(r"\n?you>\s*$", "", chunk_txt)
        else:
            lines = chunk_txt.split("\n")
            filtered = []
            skip_cmd_wrap = False
            for ln in lines:
                if ln.strip() == "'":
                    continue
                if "/opt/llama/llama-cli " in ln:
                    skip_cmd_wrap = True
                    continue
                if skip_cmd_wrap:
                    if ln.strip().startswith(("Loading model", "build", "▄", "█", "▀")):
                        skip_cmd_wrap = False
                    else:
                        continue
                if ln.strip().startswith(("warning:", "available commands:", "/exit", "/regen", "/clear", "/read", "/glob")):
                    continue
                filtered.append(ln)
            chunk_txt = "\n".join(filtered)
            chunk_txt = re.sub(r"\n{3,}", "\n\n", chunk_txt)
            chunk_txt = re.sub(r"\n>[^\n]*$", "", chunk_txt)
    else:
        cmd = item[f"{side}_cmd"]
        if chunk_txt.startswith(cmd):
            chunk_txt = chunk_txt[len(cmd) :].lstrip("\n")
        elif side == "z":
            lines_c = chunk_txt.split("\n", 1)
            if cmd in lines_c[0]:
                chunk_txt = lines_c[1] if len(lines_c) > 1 else ""
        if side == "z":
            chunk_txt = re.sub(r"\n?you>\s*$", "", chunk_txt)
        else:
            chunk_txt = re.sub(r"\n>[^\n]*$", "", chunk_txt)
    return chunk_txt.strip("\n")


def text_up_to(rounds_tl, side, t):
    parts = []
    for item in rounds_tl:
        if t < item["t_start"]:
            break
        local_t = t - item["t_start"]
        if item["idx"] > 0:
            if side == "z":
                parts.append(f"\nyou> {item['z_cmd']}")
            else:
                parts.append(f"\n> {item['l_cmd']}")
        evs = item[f"{side}_events"]
        acc = []
        for et, s in evs:
            if et <= local_t:
                acc.append(s)
            else:
                break
        chunk_txt = clean_round_chunk("".join(acc), side, item)
        if chunk_txt:
            parts.append(chunk_txt)
    return "\n".join(parts)


def is_logo_line(ln):
    return any(ch in ln for ch in "█▀▄╗║╔╝═╚") and not ln.startswith(("uart:~$", "you>"))


def draw_logo_line(draw, x, y, line, font_mono, accent, char_w, line_h):
    shadow = (max(0, accent[0] // 2), max(0, int(accent[1] * 0.65)), max(0, int(accent[2] * 0.72)))
    cx = x
    w_px = int(round(char_w))
    for ch in line:
        ix = int(round(cx))
        if ch == "█":
            draw.rectangle([ix, y, ix + w_px - 1, y + line_h - 1], fill=accent)
        elif ch == "▀":
            draw.rectangle([ix, y, ix + w_px - 1, y + line_h // 2], fill=accent)
        elif ch == "▄":
            draw.rectangle([ix, y + line_h // 2, ix + w_px - 1, y + line_h - 1], fill=accent)
        elif ch in "╗║╔╝═╚":
            draw.text((ix, y), ch, font=font_mono, fill=shadow)
        elif ch != " ":
            draw.text((ix, y), ch, font=font_mono, fill=accent)
        cx += char_w


def render_video(z_rounds, l_rounds):
    W, H, FPS = 1920, 1080, 30
    font_hdr = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 18)
    font_badge = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 17)
    font_mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 18)
    font_cjk = ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 18)
    char_w = 10.85
    line_h = 25

    timeline, total_dur = build_timeline(z_rounds, l_rounds)
    n_frames = int(total_dur * FPS)
    print(f"[render] Rendering {n_frames} frames ({total_dur:.2f}s @ {FPS}fps) -> {OUT_MP4}")

    ff_cmd = [
        "/opt/homebrew/bin/ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        OUT_MP4,
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    margin = 20
    gap = 18
    pane_w = (W - margin * 2 - gap) // 2
    pane_y = margin
    pane_h = H - margin * 2
    title_h = 42
    left_x = margin
    right_x = margin + pane_w + gap
    max_cols = int((pane_w - 40) // char_w)
    max_lines = (pane_h - title_h - 32) // line_h

    boot_frame_idx = int(min(1.6, total_dur * 0.15) * FPS)
    mid_frame_idx = int(n_frames * 0.52)
    end_frame_idx = n_frames - 2

    for fidx in range(n_frames):
        t = fidx / FPS
        img = Image.new("RGB", (W, H), (10, 12, 16))
        draw = ImageDraw.Draw(img)

        cur = timeline[-1]
        for item in timeline:
            if t <= item["t_end"] + 1.1:
                cur = item
                break

        for side, px, title, accent in [
            ("z", left_x, "zLLM on Zephyr RTOS  ·  ARM64 HVF (4 vCPU)", (74, 222, 128)),
            ("l", right_x, "Debian Linux llama.cpp  ·  ARM64 HVF (4 vCPU)", (192, 132, 252)),
        ]:
            draw.rounded_rectangle(
                [px, pane_y, px + pane_w, pane_y + pane_h],
                radius=12,
                fill=(18, 20, 24),
                outline=(52, 57, 66),
                width=1,
            )
            draw.rounded_rectangle(
                [px + 1, pane_y + 1, px + pane_w - 1, pane_y + title_h],
                radius=11,
                fill=(32, 35, 42),
            )
            draw.rectangle(
                [px + 1, pane_y + title_h - 10, px + pane_w - 1, pane_y + title_h],
                fill=(32, 35, 42),
            )
            draw.line(
                [(px + 1, pane_y + title_h), (px + pane_w - 1, pane_y + title_h)],
                fill=(48, 52, 60),
                width=1,
            )

            ty_dot = pane_y + 15
            for idx_dot, dcol in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
                dx = px + 16 + idx_dot * 20
                draw.ellipse([dx, ty_dot, dx + 12, ty_dot + 12], fill=dcol)

            draw.text((px + 84, pane_y + 11), title, font=font_hdr, fill=(224, 229, 236))

            el = max(0.0, t - cur["t_start"])
            dur = cur[f"{side}_dur"]
            tps = cur[f"{side}_tps"]
            if t < cur["t_start"]:
                pill, pcol = "", (130, 138, 148)
            elif el < dur:
                pill, pcol = f"{el:.2f}s", (245, 194, 76)
            else:
                if tps is not None:
                    pill, pcol = f"{tps:.1f} t/s", accent
                else:
                    pill, pcol = f"{dur:.2f}s", accent
            if pill:
                tw = draw.textlength(pill, font=font_badge)
                draw.text((px + pane_w - tw - 18, pane_y + 12), pill, font=font_badge, fill=pcol)

            txt = text_up_to(timeline, side, t)
            lines = wrap_terminal_lines(txt, max_cols)
            vis = lines[-max_lines:] if len(lines) > max_lines else lines
            ty = pane_y + title_h + 16
            for ln in vis:
                if is_logo_line(ln):
                    draw_logo_line(draw, px + 20, ty, ln, font_mono, accent, char_w, line_h)
                elif ln.startswith("you> "):
                    prefix = "you> "
                    rest = ln[len(prefix) :]
                    draw_mixed_line(draw, px + 20, ty, prefix, font_mono, font_cjk, (103, 182, 255), char_w)
                    draw_mixed_line(draw, px + 20 + len(prefix) * char_w, ty, rest, font_mono, font_cjk, (255, 226, 138), char_w)
                elif ln.startswith("> "):
                    prefix = "> "
                    rest = ln[len(prefix) :]
                    draw_mixed_line(draw, px + 20, ty, prefix, font_mono, font_cjk, (103, 182, 255), char_w)
                    draw_mixed_line(draw, px + 20 + len(prefix) * char_w, ty, rest, font_mono, font_cjk, (255, 226, 138), char_w)
                elif ln.startswith("uart:~$") or ln.startswith("linux-hvf:~#"):
                    draw_mixed_line(draw, px + 20, ty, ln, font_mono, font_cjk, (103, 182, 255), char_w)
                elif ln.startswith("[ Prompt:"):
                    draw_mixed_line(draw, px + 20, ty, ln, font_mono, font_cjk, accent, char_w)
                elif ln.startswith(("os      :", "model   :", "Entering interactive", "commands:", "build ", "model ", "ftype ", "modalities ")):
                    draw_mixed_line(draw, px + 20, ty, ln, font_mono, font_cjk, (152, 160, 174), char_w)
                else:
                    draw_mixed_line(draw, px + 20, ty, ln, font_mono, font_cjk, (236, 240, 246), char_w)
                ty += line_h

        if fidx == boot_frame_idx:
            img.save(os.path.join(SCRATCH, "video_preview_boot.png"))
        if fidx == mid_frame_idx:
            img.save(os.path.join(SCRATCH, "video_preview_mid.png"))
        if fidx == end_frame_idx:
            img.save(os.path.join(SCRATCH, "video_preview_end.png"))

        ff.stdin.write(img.tobytes())

    ff.stdin.close()
    err = ff.stderr.read().decode("utf-8", errors="replace")
    rc = ff.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err}")
    print(f"[render] Done: {OUT_MP4} ({os.path.getsize(OUT_MP4) / (1024 * 1024):.2f} MiB)")

    os.makedirs(os.path.dirname(OUT_GIF), exist_ok=True)
    palette = os.path.join(SCRATCH, "demo_palette.png")
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", OUT_MP4,
        "-vf", "fps=12,scale=1280:-1:flags=lanczos,palettegen=max_colors=96:stats_mode=diff",
        palette,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-i", OUT_MP4, "-i", palette,
        "-lavfi", "fps=12,scale=1280:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
        OUT_GIF,
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"[render] Done: {OUT_GIF} ({os.path.getsize(OUT_GIF) / (1024 * 1024):.2f} MiB)")


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    z_path = os.path.join(SCRATCH, "zephyr_capture.json")
    l_path = os.path.join(SCRATCH, "llama_capture.json")
    if "--rerender" in sys.argv and os.path.exists(z_path) and os.path.exists(l_path):
        with open(z_path, encoding="utf-8") as f:
            z_rounds = json.load(f)
        with open(l_path, encoding="utf-8") as f:
            l_rounds = json.load(f)
    else:
        z_rounds = capture_zephyr()
        time.sleep(1.5)
        l_rounds = capture_llama_hvf()
        with open(z_path, "w", encoding="utf-8") as f:
            json.dump(z_rounds, f, ensure_ascii=False, indent=2)
        with open(l_path, "w", encoding="utf-8") as f:
            json.dump(l_rounds, f, ensure_ascii=False, indent=2)
    render_video(z_rounds, l_rounds)


if __name__ == "__main__":
    main()

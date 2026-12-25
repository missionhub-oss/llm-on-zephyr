# SPDX-License-Identifier: Apache-2.0

import codecs
import os
import pty
import re
import select
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSETS = os.path.join(ROOT, "assets")
DEFAULT_ELF = os.path.join(os.path.dirname(ROOT), "build", "app-virt", "zephyr", "zephyr.elf")

BG_OUTER = (13, 17, 23)
BG_TERM = (15, 19, 26)
BG_CHROME = (24, 30, 40)
BORDER_COL = (48, 54, 61)
FG_DEFAULT = (224, 232, 240)
FG_DIM = (139, 148, 158)
FG_GREEN = (74, 222, 128)
FG_CYAN = (56, 189, 248)
FG_YELLOW = (250, 204, 21)
FG_RED = (248, 113, 113)
FG_MAGENTA = (192, 132, 252)

ANSI_16 = {
    30: (30, 35, 45),
    31: FG_RED,
    32: FG_GREEN,
    33: FG_YELLOW,
    34: (96, 165, 250),
    35: FG_MAGENTA,
    36: FG_CYAN,
    37: FG_DEFAULT,
    90: FG_DIM,
    91: (252, 165, 165),
    92: (134, 239, 172),
    93: (253, 224, 71),
    94: (147, 197, 253),
    95: (216, 180, 254),
    96: (103, 232, 249),
    97: (248, 250, 252),
}

CSI_RE = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])")


def load_font(size):
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


class TerminalScreen:
    def __init__(self, cols=84, rows=26):
        self.cols = cols
        self.rows = rows
        self.reset()

    def reset(self):
        self.grid = [
            [(" ", FG_DEFAULT, BG_TERM) for _ in range(self.cols)]
            for _ in range(self.rows)
        ]
        self.cx = 0
        self.cy = 0
        self.fg = FG_DEFAULT
        self.bg = BG_TERM

    def scroll_up(self):
        self.grid.pop(0)
        self.grid.append([(" ", FG_DEFAULT, BG_TERM) for _ in range(self.cols)])

    def put_char(self, ch):
        if ch == "\r":
            self.cx = 0
            return
        if ch == "\n":
            self.cy += 1
            if self.cy >= self.rows:
                self.cy = self.rows - 1
                self.scroll_up()
            return
        if ch == "\b":
            if self.cx > 0:
                self.cx -= 1
            return
        if ch == "\t":
            nxt = (self.cx + 4) & ~3
            while self.cx < nxt and self.cx < self.cols:
                self.put_char(" ")
            return
        if ord(ch) < 32:
            return
        if self.cx >= self.cols:
            self.cx = 0
            self.cy += 1
            if self.cy >= self.rows:
                self.cy = self.rows - 1
                self.scroll_up()
        self.grid[self.cy][self.cx] = (ch, self.fg, self.bg)
        self.cx += 1

    def apply_sgr(self, params):
        if not params:
            self.fg = FG_DEFAULT
            self.bg = BG_TERM
            return
        i = 0
        while i < len(params):
            p = params[i]
            if p == 0:
                self.fg = FG_DEFAULT
                self.bg = BG_TERM
            elif p == 1:
                pass
            elif p == 39:
                self.fg = FG_DEFAULT
            elif p == 49:
                self.bg = BG_TERM
            elif p in ANSI_16:
                self.fg = ANSI_16[p]
            elif (p - 10) in ANSI_16 and 40 <= p <= 47:
                self.bg = ANSI_16[p - 10]
            elif p == 38 and i + 4 < len(params) and params[i + 1] == 2:
                self.fg = (params[i + 2], params[i + 3], params[i + 4])
                i += 4
            elif p == 48 and i + 4 < len(params) and params[i + 1] == 2:
                self.bg = (params[i + 2], params[i + 3], params[i + 4])
                i += 4
            i += 1

    def feed(self, text):
        pos = 0
        n = len(text)
        while pos < n:
            if text[pos] == "\x1b":
                m = CSI_RE.match(text, pos)
                if m:
                    raw_params, cmd = m.group(1), m.group(2)
                    nums = [int(x) for x in raw_params.lstrip("?").split(";") if x.isdigit()]
                    if cmd == "m":
                        self.apply_sgr(nums)
                    elif cmd in ("H", "f"):
                        r = (nums[0] - 1) if len(nums) >= 1 and nums[0] > 0 else 0
                        c = (nums[1] - 1) if len(nums) >= 2 and nums[1] > 0 else 0
                        self.cy = max(0, min(self.rows - 1, r))
                        self.cx = max(0, min(self.cols - 1, c))
                    elif cmd == "J":
                        mode = nums[0] if nums else 0
                        if mode in (2, 3):
                            self.reset()
                    elif cmd == "K":
                        for x in range(self.cx, self.cols):
                            self.grid[self.cy][x] = (" ", FG_DEFAULT, BG_TERM)
                    elif cmd == "D":
                        step = nums[0] if nums else 1
                        self.cx = max(0, self.cx - step)
                    elif cmd == "C":
                        step = nums[0] if nums else 1
                        self.cx = min(self.cols - 1, self.cx + step)
                    pos = m.end()
                    continue
                pos += 1
                continue
            self.put_char(text[pos])
            pos += 1


def draw_box_glyph(draw, ch, x, y, cw, ch_h, col):
    mx = x + cw // 2
    my = y + ch_h // 2
    x1 = x + cw - 1
    y1 = y + ch_h - 1
    if ch == "─":
        draw.line([(x, my), (x1, my)], fill=col, width=1)
    elif ch == "│":
        draw.line([(mx, y), (mx, y1)], fill=col, width=1)
    elif ch in ("╭", "┌"):
        draw.line([(mx, my), (x1, my)], fill=col, width=1)
        draw.line([(mx, my), (mx, y1)], fill=col, width=1)
    elif ch in ("╮", "┐"):
        draw.line([(x, my), (mx, my)], fill=col, width=1)
        draw.line([(mx, my), (mx, y1)], fill=col, width=1)
    elif ch in ("╰", "└"):
        draw.line([(mx, y), (mx, my)], fill=col, width=1)
        draw.line([(mx, my), (x1, my)], fill=col, width=1)
    elif ch in ("╯", "┘"):
        draw.line([(mx, y), (mx, my)], fill=col, width=1)
        draw.line([(x, my), (mx, my)], fill=col, width=1)
    elif ch == "├":
        draw.line([(mx, y), (mx, y1)], fill=col, width=1)
        draw.line([(mx, my), (x1, my)], fill=col, width=1)
    elif ch == "┤":
        draw.line([(mx, y), (mx, y1)], fill=col, width=1)
        draw.line([(x, my), (mx, my)], fill=col, width=1)
    else:
        return False
    return True


def draw_braille(draw, code, x, y, cw, ch_h, col):
    bits = code - 0x2800
    if bits == 0:
        return
    dot_pos = [
        (0x01, 0, 0), (0x02, 0, 1), (0x04, 0, 2), (0x40, 0, 3),
        (0x08, 1, 0), (0x10, 1, 1), (0x20, 1, 2), (0x80, 1, 3),
    ]
    dx = max(2, cw // 2)
    dy = max(2, ch_h // 4)
    ox = x + max(1, (cw - 2 * dx) // 2)
    oy = y + max(1, (ch_h - 4 * dy) // 2)
    r = max(1, min(dx, dy) // 2)
    for mask, gx, gy in dot_pos:
        if bits & mask:
            px = ox + gx * dx + dx // 2
            py = oy + gy * dy + dy // 2
            draw.rectangle([px - r // 2, py - r // 2, px + r // 2, py + r // 2], fill=col)


def render_screen(screen, title, font, title_font, cw=10, ch_h=19, pad_x=18, pad_y=14,
                  highlight_tokens=False, target_size=None):
    chrome_h = 34
    if target_size is not None:
        w, h = target_size
        pad_x = max(8, (w - screen.cols * cw) // 2)
        pad_y = max(8, (h - chrome_h - screen.rows * ch_h) // 2)
    else:
        w = screen.cols * cw + pad_x * 2
        h = chrome_h + screen.rows * ch_h + pad_y * 2
    img = Image.new("RGB", (w, h), BG_OUTER)
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([1, 1, w - 2, h - 2], radius=10, fill=BG_TERM, outline=BORDER_COL, width=1)
    draw.rounded_rectangle([1, 1, w - 2, chrome_h], radius=10, fill=BG_CHROME)
    draw.rectangle([1, chrome_h - 10, w - 2, chrome_h], fill=BG_CHROME)
    draw.line([(1, chrome_h), (w - 2, chrome_h)], fill=BORDER_COL, width=1)

    for idx, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 18 + idx * 18
        cy = chrome_h // 2
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=c)
    if title:
        draw.text((76, 9), title, font=title_font, fill=FG_DIM)

    ox = pad_x
    oy = chrome_h + pad_y
    for r in range(screen.rows):
        row = screen.grid[r]
        line_str = "".join(cell[0] for cell in row)
        row_tint = None
        if highlight_tokens:
            if "HALT_FOR_DUMP" in line_str or "trapped=DIV0" in line_str:
                row_tint = FG_YELLOW
            elif "CLEARED:" in line_str or "PASS" in line_str or "patched & healed" in line_str:
                row_tint = FG_GREEN
            elif line_str.lstrip().startswith("uart:~$"):
                row_tint = FG_CYAN

        y = oy + r * ch_h
        for c in range(screen.cols):
            ch, fg, bg = row[c]
            x = ox + c * cw
            if ch == "▀":
                half = ch_h // 2
                draw.rectangle([x, y, x + cw - 1, y + half - 1], fill=fg)
                draw.rectangle([x, y + half, x + cw - 1, y + ch_h - 1], fill=bg)
                continue
            if bg != BG_TERM:
                draw.rectangle([x, y, x + cw - 1, y + ch_h - 1], fill=bg)
            if ch == " ":
                continue
            use_fg = row_tint if (row_tint is not None and fg == FG_DEFAULT) else fg
            code = ord(ch)
            if 0x2800 <= code <= 0x28FF:
                draw_braille(draw, code, x, y, cw, ch_h, use_fg)
            elif ch == "█":
                draw.rectangle([x + 1, y + 2, x + cw - 1, y + ch_h - 3], fill=use_fg)
            elif ch == "░":
                draw.rectangle([x + 1, y + 2, x + cw - 1, y + ch_h - 3], fill=(42, 50, 64))
            elif ch == "◆":
                mx, my = x + cw // 2, y + ch_h // 2
                draw.polygon([(mx, my - 4), (mx + 4, my), (mx, my + 4), (mx - 4, my)], fill=use_fg)
            elif ch == "·":
                mx, my = x + cw // 2, y + ch_h // 2
                draw.rectangle([mx, my, mx + 1, my + 1], fill=FG_DIM)
            elif draw_box_glyph(draw, ch, x, y, cw, ch_h, use_fg):
                pass
            else:
                draw.text((x, y + 1), ch, font=font, fill=use_fg)
    return img


def save_gif(frames, delays_ms, out_path):
    if not frames:
        raise RuntimeError(f"No frames to save for {out_path}")
    pal_frames = [
        f.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for f in frames
    ]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=delays_ms,
        loop=0,
        optimize=True,
    )
    sz_kb = os.path.getsize(out_path) / 1024.0
    print(f"WROTE {out_path} ({len(frames)} frames, {frames[0].size[0]}x{frames[0].size[1]}, {sz_kb:.1f} KiB)")


class ZephyrSession:
    def __init__(self, elf_path):
        self.master, slave = pty.openpty()
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.proc = subprocess.Popen(
            [
                "qemu-system-aarch64",
                "-machine", "virt,gic-version=3",
                "-accel", "hvf",
                "-cpu", "host",
                "-smp", "4",
                "-m", "2G",
                "-nographic",
                "-kernel", elf_path,
            ],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        self.wait_prompt(10.0)

    def read_chunk(self, timeout=0.05):
        r, _, _ = select.select([self.master], [], [], timeout)
        if not r:
            return ""
        try:
            data = os.read(self.master, 16384)
        except OSError:
            return ""
        return self.decoder.decode(data, final=False)

    def wait_prompt(self, timeout=15.0):
        buf = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            chunk = self.read_chunk(0.05)
            if chunk:
                buf.append(chunk)
                joined = "".join(buf)
                if "uart:~$" in joined[-64:]:
                    return joined
        return "".join(buf)

    def run_cmd(self, cmd, timeout=20.0):
        os.write(self.master, (cmd + "\r").encode())
        return self.wait_prompt(timeout)

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        os.close(self.master)


def strip_prompt_echo(raw, cmd):
    clean = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)
    lines = [l.rstrip("\r") for l in clean.splitlines()]
    out = []
    skipped_cmd = False
    for line in lines:
        s = line.strip()
        if not skipped_cmd and cmd in s:
            skipped_cmd = True
            continue
        if s == "uart:~$" or s.startswith("uart:~$ "):
            continue
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


TARGET_SIZE = (856, 556)


def animate_typed_command(screen, cmd, frames, delays, title, font, title_font, cw, ch_h):
    screen.feed("\x1b[36muart:~$\x1b[0m ")
    frames.append(render_screen(screen, title, font, title_font, cw, ch_h,
                                highlight_tokens=True, target_size=TARGET_SIZE))
    delays.append(240)
    step = 2 if len(cmd) > 16 else 1
    for i in range(0, len(cmd), step):
        screen.feed(cmd[i:i + step])
        frames.append(render_screen(screen, title, font, title_font, cw, ch_h,
                                    highlight_tokens=True, target_size=TARGET_SIZE))
        delays.append(50)
    screen.feed("\r\n")
    frames.append(render_screen(screen, title, font, title_font, cw, ch_h,
                                highlight_tokens=True, target_size=TARGET_SIZE))
    delays.append(160)


def record_surgeon_demo(session, font, title_font):
    screen = TerminalScreen(cols=88, rows=21)
    title = "Kernel Surgeon"
    frames, delays = [], []
    for cmd in ("zllm guard surgeon udf", "zllm guard surgeon div0", "zllm guard surgeon spinlock"):
        animate_typed_command(screen, cmd, frames, delays, title, font, title_font, 9, 23)
        raw = session.run_cmd(cmd)
        for line in strip_prompt_echo(raw, cmd).splitlines():
            if not line.strip():
                continue
            screen.feed(line + "\r\n")
            frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                        highlight_tokens=True, target_size=TARGET_SIZE))
            delays.append(160)
        screen.feed("\r\n")
        frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                    highlight_tokens=True, target_size=TARGET_SIZE))
        delays.append(900)
    screen.feed("\x1b[36muart:~$\x1b[0m ")
    frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                highlight_tokens=True, target_size=TARGET_SIZE))
    delays.append(2200)
    save_gif(frames, delays, os.path.join(ASSETS, "demo-surgeon.gif"))


def record_jev_demo(session, font, title_font):
    screen = TerminalScreen(cols=88, rows=21)
    title = "JEV1 Guard"
    frames, delays = [], []
    for cmd in ("zllm guard jev status", "zllm guard jev demo", "zllm guard jev bench", "zllm guard jev status"):
        animate_typed_command(screen, cmd, frames, delays, title, font, title_font, 9, 23)
        raw = session.run_cmd(cmd)
        for line in strip_prompt_echo(raw, cmd).splitlines():
            if not line.strip():
                continue
            screen.feed(line + "\r\n")
            frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                        highlight_tokens=True, target_size=TARGET_SIZE))
            delays.append(150)
        screen.feed("\r\n")
        frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                    highlight_tokens=True, target_size=TARGET_SIZE))
        delays.append(800)
    screen.feed("\x1b[36muart:~$\x1b[0m ")
    frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                highlight_tokens=True, target_size=TARGET_SIZE))
    delays.append(2200)
    save_gif(frames, delays, os.path.join(ASSETS, "demo-jev.gif"))


def record_games_demo(session, font, title_font):
    # Full-bleed 64x16 half-block pixel canvas matched to TARGET_SIZE (856x556)
    screen = TerminalScreen(cols=64, rows=16)

    for app_name, title, count, out_name in (
        ("arkanoid", "Arkanoid", 32, "demo-arkanoid.gif"),
        ("cube3d", "Cube3D", 24, "demo-cube3d.gif"),
    ):
        frames, delays = [], []
        cmd = f"zllm app run {app_name} ansi {count}"
        raw = session.run_cmd(cmd, timeout=35.0)
        chunks = re.split(r"\x1b\[2J\x1b\[H|\x1b\[H", raw)
        anim_chunks = [c for c in chunks[1:] if "▀" in c]
        for idx, chunk in enumerate(anim_chunks):
            if idx == len(anim_chunks) - 1 and "uart:~$" in chunk:
                chunk = chunk.split("uart:~$")[0]
            screen.reset()
            row_idx = 0
            for ln in chunk.splitlines():
                if "▀" in ln and row_idx < 16:
                    screen.cy = row_idx
                    screen.cx = 0
                    screen.feed(ln.rstrip("\r"))
                    row_idx += 1
            frames.append(
                render_screen(screen, title, font, title_font, cw=13, ch_h=31,
                              highlight_tokens=False, target_size=TARGET_SIZE)
            )
            delays.append(95)
        save_gif(frames, delays, os.path.join(ASSETS, out_name))


def record_heal_demo(session, font, title_font):
    screen = TerminalScreen(cols=88, rows=21)
    title = "Self-Healing Sandbox"
    frames, delays = [], []
    for cmd in ("zllm app list", "zllm app heal fault_div0", "zllm app list"):
        animate_typed_command(screen, cmd, frames, delays, title, font, title_font, 9, 23)
        raw = session.run_cmd(cmd)
        for line in strip_prompt_echo(raw, cmd).splitlines():
            if line.strip():
                screen.feed(line + "\r\n")
        frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                    highlight_tokens=True, target_size=TARGET_SIZE))
        delays.append(950)
        screen.feed("\r\n")
    screen.feed("\x1b[36muart:~$\x1b[0m ")
    frames.append(render_screen(screen, title, font, title_font, 9, 23,
                                highlight_tokens=True, target_size=TARGET_SIZE))
    delays.append(2200)
    save_gif(frames, delays, os.path.join(ASSETS, "demo-heal.gif"))


def record_train_demo(session, font, title_font):
    screen = TerminalScreen(cols=82, rows=26)
    title = "Mini-GPT Trainer"
    frames, delays = [], []

    cmd = "zllm train 80 tui"
    animate_typed_command(screen, cmd, frames, delays, title, font, title_font, 10, 19)
    raw = session.run_cmd(cmd, timeout=30.0)

    parts = raw.split("╭──")
    tui_frames = []
    for p in parts[1:]:
        body = "╭──" + p
        end_idx = body.find("╰──")
        if end_idx != -1:
            eol = body.find("\n", end_idx)
            frame_txt = body[:eol + 1] if eol != -1 else body
            tui_frames.append(frame_txt)

    if len(tui_frames) > 28:
        idxs = sorted({0, len(tui_frames) - 1} | {int(i * (len(tui_frames) - 1) / 27) for i in range(28)})
        selected = [tui_frames[i] for i in idxs]
    else:
        selected = tui_frames

    for idx, ftxt in enumerate(selected):
        screen.reset()
        screen.feed(ftxt)
        frames.append(render_screen(screen, title, font, title_font, 10, 19,
                                    highlight_tokens=False, target_size=TARGET_SIZE))
        delays.append(160 if idx + 1 < len(selected) else 2400)

    save_gif(frames, delays, os.path.join(ASSETS, "demo-train.gif"))


def main():
    elf = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ELF
    if not os.path.exists(elf):
        raise SystemExit(f"ELF not found: {elf}")
    font = load_font(14)
    title_font = load_font(13)
    session = ZephyrSession(elf)
    try:
        record_surgeon_demo(session, font, title_font)
        record_games_demo(session, font, title_font)
        record_heal_demo(session, font, title_font)
        record_jev_demo(session, font, title_font)
        record_train_demo(session, font, title_font)
    finally:
        session.close()


if __name__ == "__main__":
    main()

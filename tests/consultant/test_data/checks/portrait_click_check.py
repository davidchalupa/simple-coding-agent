"""Behavioral check: a click on the center of each party portrait must select that portrait, in the windowed
start size and at several fullscreen sizes. Exit codes: 0 = pass, 1 = behavior wrong, 2 = check could not run."""
import os
import sys
import traceback
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def cannot_run(message):
    print("CHECK_ERROR: " + message)
    sys.exit(2)


def main():
    try:
        import pygame
        import dungeon
        import ui.common as common
    except BaseException:
        cannot_run("import failed:\n" + traceback.format_exc()[-1800:])

    for name in ("handle_mouse_click", "check_party_portrait_click", "get_viewport_rect",
                 "display", "VIRTUAL_WIDTH", "VIRTUAL_HEIGHT"):
        if not hasattr(dungeon, name):
            cannot_run(f"dungeon.{name} not found; adapt this check to the current code")

    seen = []
    original_lookup = dungeon.check_party_portrait_click

    def spy(*args, **kwargs):
        result = original_lookup(*args, **kwargs)
        seen.append(result)
        return result

    dungeon.check_party_portrait_click = spy

    rects = list(common.global_party_portrait_rects)
    if not rects:
        try:
            from ui import hud
            hud.draw_party_ui(dungeon.display.game_surface)
        except BaseException:
            cannot_run("could not draw the party UI to get portrait rects:\n" + traceback.format_exc()[-1500:])
        rects = list(common.global_party_portrait_rects)
    if not rects:
        cannot_run("no party portrait rects available")

    init = (getattr(dungeon, "INIT_WIDTH", 0), getattr(dungeon, "INIT_HEIGHT", 0))
    if min(init) < 400:
        init = (1000, 800)
    sizes = [(1920, 1080), (2560, 1440), (1366, 768), (1280, 1024)]
    desktop = (getattr(dungeon, "DESKTOP_WIDTH", 0), getattr(dungeon, "DESKTOP_HEIGHT", 0))
    if min(desktop) >= 640 and desktop not in sizes:
        sizes.append(desktop)
    scenarios = [("windowed", init)] + [("fullscreen", s) for s in sizes]

    failures, checked = [], 0
    for mode, (w, h) in scenarios:
        try:
            dungeon.display.window = pygame.display.set_mode((w, h))
            dungeon.display.is_fullscreen = (mode == "fullscreen")
        except BaseException:
            cannot_run(f"could not set up a {w}x{h} display:\n" + traceback.format_exc()[-1500:])
        vp = dungeon.get_viewport_rect(w, h)
        for i, rect in enumerate(rects):
            wx = int(round(vp.x + rect.centerx * vp.width / dungeon.VIRTUAL_WIDTH))
            wy = int(round(vp.y + rect.centery * vp.height / dungeon.VIRTUAL_HEIGHT))
            seen.clear()
            try:
                dungeon.handle_mouse_click(
                    SimpleNamespace(pos=(wx, wy), button=1, type=pygame.MOUSEBUTTONDOWN))
            except Exception:
                pass  # later parts of the handler may need game state; only the portrait lookup matters here
            got = seen[-1] if seen else "lookup never reached"
            checked += 1
            if got != i:
                failures.append(f"  {mode} {w}x{h}: click on portrait {i} at {(wx, wy)} -> {got}")

    if failures:
        print(f"FAIL: {len(failures)} of {checked} clicks did not select the clicked portrait")
        print("\n".join(failures[:12]))
        sys.exit(1)
    print(f"PASS: {checked} clicks selected the right portrait")
    sys.exit(0)


try:
    main()
except SystemExit:
    raise
except BaseException:
    cannot_run("unexpected error:\n" + traceback.format_exc()[-1800:])

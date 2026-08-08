import os
import sys
import numpy as np
import cv2
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from virtual_bg import VirtualBackground

W, H = 640, 480
GREEN = (0, 255, 0)


def person_mask(cx, with_pocket):
    m = np.zeros((H, W), dtype=np.float32)
    cv2.circle(m, (cx, int(H * 0.3)), 45, 0.9, -1)
    cv2.rectangle(m, (cx - 55, int(H * 0.32)), (cx + 55, H - 5), 0.9, -1)
    if with_pocket:
        cv2.rectangle(m, (cx - 12, int(H * 0.36)), (cx + 12, int(H * 0.44)), 0.0, -1)
    return m


ARM = (int(H * 0.38), int(H * 0.42), int(H * 0.6))


def person_mask_arm(cx, arm=True):
    m = np.zeros((H, W), dtype=np.float32)
    cv2.circle(m, (cx, int(H * 0.3)), 45, 0.9, -1)
    cv2.rectangle(m, (cx - 55, int(H * 0.32)), (cx + 55, H - 5), 0.9, -1)
    y0, y1, y2 = ARM
    if arm:
        cv2.rectangle(m, (cx + 40, y0), (cx + 80, y2), 0.9, -1)
    return m


def person_mask_weak_cloth(cx):
    """Torso mostly confident, one clothing patch soft (0.5) — the exact
    low-confidence region that used to get cut and leak the bg image."""
    m = person_mask_arm(cx, True)
    cv2.rectangle(m, (cx - 45, int(H * 0.40)), (cx - 15, int(H * 0.52)), 0.5, -1)
    return m


def make_frame(cx, pocket_color=(90, 60, 200)):
    f = np.zeros((H, W, 3), dtype=np.uint8)
    f[:] = (105, 100, 95)
    cv2.circle(f, (cx, int(H * 0.3)), 45, (180, 180, 180), -1)
    cv2.rectangle(f, (cx - 55, int(H * 0.32)), (cx + 55, H - 5), (180, 180, 180), -1)
    cv2.rectangle(f, (cx - 12, int(H * 0.36)), (cx + 12, int(H * 0.44)), pocket_color, -1)
    return f


PILLOW_BGR = (30, 120, 200)  # warm orange, mid value (avoid pure bright red)


def make_frame_pillow(cx, attached=True):
    f = make_frame(cx)
    fb = f.copy()
    if attached:
        cv2.rectangle(fb, (cx + 5, int(H * 0.80)), (cx + 170, H - 10), PILLOW_BGR, -1)
    else:
        cv2.rectangle(fb, (int(W * 0.05), int(H * 0.80)), (int(W * 0.30), H - 10), PILLOW_BGR, -1)
    return fb


def person_mask_pillow(cx, attached=True, score=0.5):
    m = person_mask_arm(cx, True)
    if attached:
        cv2.rectangle(m, (cx + 5, int(H * 0.80)), (cx + 170, H - 10), score, -1)
    else:
        cv2.rectangle(m, (int(W * 0.05), int(H * 0.80)), (int(W * 0.30), H - 10), score, -1)
    return m


def giant_wall_mask(cx):
    m = np.full((H, W), 0.40, dtype=np.float32)
    cv2.circle(m, (cx, int(H * 0.3)), 45, 0.9, -1)
    cv2.rectangle(m, (cx - 55, int(H * 0.32)), (cx + 55, H - 5), 0.9, -1)
    return m


def run_frames(masks, frames):
    vb = make_vb(masks)
    out = mask = None
    for f in frames:
        out, mask, frozen = vb.compose_frame(f.copy())
    return out, mask, vb


class FakeSeg:
    def __init__(self, masks):
        self.masks = list(masks)
        self.i = 0

    def process(self, rgb):
        m = self.masks[min(self.i, len(self.masks) - 1)]
        self.i += 1
        return SimpleNamespace(segmentation_mask=m)


def make_vb(masks):
    vb = VirtualBackground("__no_such_dir__")
    vb.segmentor = FakeSeg(masks)
    return vb


def pocket_center():
    return (W // 2, int(H * 0.40))


def test_fill_holes_unit():
    bin_img = np.zeros((9, 9), dtype=np.float32)
    bin_img[1:-1, 1:-1] = 1.0
    bin_img[4, 4] = 0.0
    out = VirtualBackground._fill_holes(bin_img)
    assert out[4, 4] == 1.0, "interior hole must be filled"
    outer = np.zeros((9, 9), dtype=np.float32)
    outer[1:-1, 1:-1] = 1.0
    outer[0, 4] = 0.0
    out2 = VirtualBackground._fill_holes(outer)
    assert out2[0, 4] == 0.0, "background touching border must NOT be filled"


def test_interior_pocket_does_not_leak():
    masks = [person_mask(W // 2, True)] * 8
    frames = [make_frame(W // 2)] * 8
    vb = make_vb(masks)
    out = mask = None
    for f in frames:
        out, mask, frozen = vb.compose_frame(f.copy())
    assert not frozen
    px, py = pocket_center()
    assert mask[py, px] > 0.5, f"arm/belt gap mask={mask[py, px]:.2f} leaked to background"
    assert out[py, px][1] < 200, f"arm/belt gap composited with virtual bg: {out[py, px]}"


def test_collapse_freezes_output():
    good = person_mask(W // 2, False)
    dead = np.zeros((H, W), dtype=np.float32)
    masks = [good] * 5 + [dead] * 5 + [good] * 8
    frames = [make_frame(W // 2)] * 18
    vb = make_vb(masks)
    outs = []
    frozen_flags = []
    for f in frames:
        out, mask, frozen = vb.compose_frame(f.copy())
        outs.append(out)
        frozen_flags.append(frozen)

    assert frozen_flags[5], "collapse frame must trigger freeze"
    assert np.array_equal(outs[5], outs[4]), "frozen frame must equal last good frame"
    assert frozen_flags[6] and frozen_flags[7], "hold must cover following frames"
    assert not frozen_flags[10], "must recover after hold expires"
    px = W // 2
    py = int(H * 0.5)
    assert not (outs[10][py, px][1] > 200 and outs[10][py, px][0] < 100), "recovered frame must show person"


def test_first_frame_no_crash():
    masks = [person_mask(W // 2, False)]
    vb = make_vb(masks)
    out, mask, frozen = vb.compose_frame(make_frame(W // 2))
    assert not frozen
    assert out.shape == (H, W, 3)


def arm_center():
    return (W // 2 + 60, (ARM[0] + ARM[1]) // 2)


def test_local_collapse_does_not_flash():
    arms = person_mask_arm(W // 2, True)
    noarm = person_mask_arm(W // 2, False)
    masks = [arms] * 5 + [noarm] * 4 + [arms] * 6
    frames = [make_frame(W // 2)] * 15
    vb = make_vb(masks)
    ax, ay = arm_center()
    arm_ok = True
    for f in frames:
        out, mask, frozen = vb.compose_frame(f.copy())
        if mask[ay, ax] < 0.5:
            arm_ok = False
        assert not frozen, "local arm drop must not trigger the global freeze"
    assert arm_ok, "background flash leaked through a locally-dropped arm"


def test_interior_opacity_floor():
    masks = [person_mask_arm(W // 2, True)] * 8
    f = make_frame(W // 2)
    frames = [f.copy()] * 8
    vb = make_vb(masks)
    out = mask = None
    for fr in frames:
        out, mask, frozen = vb.compose_frame(fr)
    cx = W // 2
    py = int(H * 0.55)
    assert mask[py, cx] == 1.0, f"torso interior alpha={mask[py, cx]:.2f} is see-through"
    assert np.array_equal(out[py, cx], frames[0][py, cx]), \
        f"subject interior pixel {out[py,cx]} must be fully intact (no bg blend)"
    solid = mask == 1.0
    assert solid.mean() > 0.1, "subject must be mostly fully-opaque (no holes/transparency)"


def test_soft_clothing_never_becomes_background():
    masks = [person_mask_weak_cloth(W // 2)] * 8
    frames = [make_frame(W // 2)] * 8
    vb = make_vb(masks)
    out = mask = None
    for f in frames:
        out, mask, frozen = vb.compose_frame(f.copy())
    cx = W // 2
    px, py = cx - 30, int(H * 0.46)
    assert mask[py, px] >= 0.99, \
        f"soft clothing alpha={mask[py,px]:.2f} must stay fully opaque (bg image leaked)"
    assert np.array_equal(out[py, px], frames[-1][py, px]), \
        f"soft clothing pixel {out[py,px]} must keep subject color (bg leaked into it)"


def test_detached_orange_pillow_removed():
    masks = [person_mask_pillow(W // 2, attached=False)] * 8
    frames = [make_frame_pillow(W // 2, attached=False)] * 8
    out, mask, vb = run_frames(masks, frames)
    px, py = int(W * 0.17), H - 10
    assert mask[py, px] < 0.3, f"detached orange pillow kept as fg: alpha={mask[py,px]:.2f}"
    assert np.array_equal(out[py, px], vb.get_current_bg(frames[0].shape)[py, px]), \
        "pillow pixel must show virtual bg"


def test_attached_orange_pillow_removed_by_color():
    masks = [person_mask_pillow(W // 2, attached=True)] * 8
    frames = [make_frame_pillow(W // 2, attached=True)] * 8
    out, mask, vb = run_frames(masks, frames)
    px, py = W // 2 + 110, H - 10
    assert mask[py, px] < 0.3, f"attached orange pillow survived: alpha={mask[py,px]:.2f}"
    cx = W // 2
    assert mask[int(H * 0.5), cx] >= 0.99, "person torso must stay opaque"


def test_giant_background_wall_removed():
    masks = [giant_wall_mask(W // 2)] * 8
    frames = [make_frame(W // 2)] * 8
    out, mask, vb = run_frames(masks, frames)
    assert mask[40, 40] < 0.3, f"brown wall corner kept as fg: alpha={mask[40,40]:.2f}"
    cx = W // 2
    assert mask[int(H * 0.5), cx] >= 0.99, "person must stay opaque on wall-covered scene"


def test_bounded_recall_releases_stuck_background():
    vb = VirtualBackground("__no_such_dir__")
    h, w = 40, 40
    s = np.full((h, w), 0.99)
    vb._finalize_alpha(s, h, w)
    assert vb._sil_full.all(), "clean frame must fully adopt"
    stuck = np.full((h, w), 0.36)  # between fall(0.30) and rise(0.40) forever
    alpha = vb._finalize_alpha(stuck, h, w)
    for _ in range(int(vb._sil_age_cap)):
        alpha = vb._finalize_alpha(stuck, h, w)
    assert alpha[0, 0] == 0.0, f"stuck background beyond recall cap must release, got {alpha[0,0]:.2f}"


def main():
    tests = [test_fill_holes_unit, test_interior_pocket_does_not_leak,
             test_collapse_freezes_output, test_first_frame_no_crash,
             test_local_collapse_does_not_flash, test_interior_opacity_floor,
             test_soft_clothing_never_becomes_background,
             test_detached_orange_pillow_removed,
             test_attached_orange_pillow_removed_by_color,
             test_giant_background_wall_removed,
             test_bounded_recall_releases_stuck_background]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""
헤드룸 측정 — PCT 안정성(setting=3)이 적재율 천장인지, 휴리스틱 탓인지 분리.
세 휴리스틱을 같은 시드로 비교:
  A) deepest-BL          : z→y→x 최소 (바닥부터 좌하단)
  B) max-support         : 받침면적비 최대(가장 안정) → z 최소 tiebreak
  C) layer-flat          : z 최소 우선 + 같은 z면 받침면적비 최대 (평탄 층쌓기)
실행: python our_env_headroom.py [n_ep] [seed0]
"""
import sys, importlib.util, types
import numpy as np
np.float = float; np.int = int; np.bool = bool
CONT = "pct_envs/PctContinuous0"


def load_space():
    pkg = types.ModuleType("pcc"); pkg.__path__ = [CONT]; sys.modules["pcc"] = pkg
    for name in ["convex_hull", "PctTools", "space"]:
        spec = importlib.util.spec_from_file_location(f"pcc.{name}", f"{CONT}/{name}.py")
        m = importlib.util.module_from_spec(spec); sys.modules[f"pcc.{name}"] = m
        spec.loader.exec_module(m)
    return sys.modules["pcc.space"].Space


PALLET = (1.2, 1.0, 1.25); PVOL = PALLET[0]*PALLET[1]*PALLET[2]


def sample_box(rng):
    L = int(rng.uniform(170, 321))/1000.0; W = int(rng.uniform(170, 321))/1000.0
    H = int(rng.uniform(130, 261))/1000.0; m = int(rng.uniform(5, 61))/10.0
    return L, W, H, m


def candidates(sp, L, W, H, den, setting):
    """안정 통과 후보들: (zs, ys, xs, support_ratio, dims, idx)."""
    out = []
    for flag in (0, 1):
        bx = (W, L, H) if flag else (L, W, H)
        for pos in sp.EMSPoint(list(bx), setting):
            xs, ys, zs, xe, ye, ze = pos
            dx, dy, dz = xe-xs, ye-ys, ze-zs
            if dx <= 0 or dy <= 0 or dz <= 0:
                continue
            if sp.drop_box_virtual([dx, dy, dz], (xs, ys), False, den, setting):
                # 받침면적비 근사: 바로 아래 점유 높이와 같은 칸 비율은 env에 없으니
                # zs(=놓일 바닥높이) 기준으로 낮을수록 + 벽밀착 보너스로 근사.
                wall = int((xs < 1e-6) + (ys < 1e-6) + (abs(xe-PALLET[0]) < 1e-6) + (abs(ye-PALLET[1]) < 1e-6))
                out.append((zs, ys, xs, wall, (dx, dy, dz), (xs, ys)))
    return out


def run(sp_factory, seed, mode, n_boxes=250, setting=3):
    rng = np.random.default_rng(seed)
    sp = sp_factory()
    placed, vol = 0, 0.0
    for _ in range(n_boxes):
        L, W, H, m = sample_box(rng); den = m/max(L*W*H, 1e-9)
        cs = candidates(sp, L, W, H, den, setting)
        if not cs:
            break
        if mode == "A":      # deepest-BL
            cs.sort(key=lambda c: (round(c[0], 6), round(c[1], 6), round(c[2], 6)))
        elif mode == "B":    # max-support(=벽밀착 최대) → z 최소
            cs.sort(key=lambda c: (-c[3], round(c[0], 6)))
        else:                 # C layer-flat: z 최소 → 벽밀착 최대
            cs.sort(key=lambda c: (round(c[0], 6), -c[3], round(c[1], 6), round(c[2], 6)))
        _, _, _, _, dims, idx = cs[0]
        if not sp.drop_box(list(dims), idx, False, den, setting):
            break
        # ★ 실제 env step()과 동일: 놓은 박스 윗면에 새 EMS 생성 (이게 빠지면 1층만 쌓임)
        pb = sp.boxes[-1]
        sp.GENEMS([pb.lx, pb.ly, pb.lz,
                   round(pb.lx + pb.x, 6), round(pb.ly + pb.y, 6), round(pb.lz + pb.z, 6)])
        placed += 1; vol += dims[0]*dims[1]*dims[2]
    return placed, vol/PVOL


def main():
    n_ep = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 7000
    Space = load_space()
    fac = lambda: Space(*PALLET, 0.130, 300)
    print("=== 헤드룸 비교 (PCT setting=3 안정성 강제) ===")
    for mode, name in [("A", "deepest-BL"), ("B", "max-wall"), ("C", "layer-flat")]:
        us = [run(fac, seed0+k, mode)[1] for k in range(n_ep)]
        print(f"  {name:12s}: 평균 적재율 {np.mean(us)*100:5.2f}%  (per-ep {[f'{u*100:.0f}' for u in us]})")


if __name__ == "__main__":
    main()

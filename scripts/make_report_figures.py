"""Report figures (PNG 300 dpi + SVG, Korean labels) from the Phase 2 / Phase 3 eval files.

  .venv/bin/python scripts/make_report_figures.py --out /path/to/media/figures

fig1  Phase 2 FR3 pick: return CVaR10 / success CVaR10 / worst-region success (NoDR, UDR, RSDR)
fig2  Phase 2 success by cube mass x pad friction (UDR vs RSDR)
fig3  Phase 2 final RSDR sampler q: probability mass by mass x friction bin
fig4  Phase 3 SafePick (PPO-Lag, 5000 it): corner success and drop CVaR10 over training
fig5  Phase 3 SafePick drop cost by mass x friction at 5000 iterations (UDR vs reward RSDR)
Also writes figures.json with every plotted number.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# Validated categorical slots (dataviz reference palette, light): fixed per entity.
C = {"RSDR": "#257de0", "UDR": "#f47230", "NoDR": "#00b894"}
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_ORANGE = ["#fde3d3", "#fbc4a4", "#f8a273", "#f47230", "#d65a1c", "#a9440f", "#7a3009"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def setup_fonts():
  for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    font_manager.fontManager.addfont(f)
  plt.rcParams.update({
    "font.family": "Noto Sans CJK JP", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "svg.fonttype": "none",
  })


def save(fig, out: Path, name: str):
  fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
  fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="white")
  plt.close(fig)


def low10(x):
  s = np.sort(x)
  return float(s[: max(1, int(0.1 * len(s)))].mean())


def high10(x):
  s = np.sort(x)
  return float(s[-max(1, int(0.1 * len(s))):].mean())


def phase2_runs(root: str):
  runs = {"NoDR": [], "UDR": [], "RSDR": []}
  for f in sorted(glob.glob(f"{root}/*/*_s*/eval/eval_2000.npz")):
    method = re.search(r"_(nodr|udr|rsdr)_s(\d+)/", f).group(1)
    with np.load(f) as z:
      runs[{"nodr": "NoDR", "udr": "UDR", "rsdr": "RSDR"}[method]].append({k: z[k] for k in z.files})
  return runs


def bar_panel(ax, title, vals: dict, fmt: str, ylim=None):
  names = list(vals)
  for i, n in enumerate(names):
    v = np.asarray(vals[n])
    ax.bar(i, v.mean(), width=0.62, color=C[n], edgecolor="white", linewidth=2, zorder=2)
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color="white", edgecolor=INK, linewidth=0.7, zorder=3)
    top = ax.get_ylim()[1] if ylim is None else ylim[1]
    ax.text(i, max(v.max(), v.mean()) + 0.035 * top, fmt.format(v.mean()), ha="center", va="bottom", fontsize=9, color=INK,
            fontweight="bold", zorder=4)
  ax.set_xticks(range(len(names)), names)
  ax.set_title(title, loc="left")
  ax.grid(axis="x", visible=False)
  if ylim:
    ax.set_ylim(*ylim)


def heat(ax, M, xt, yt, ramp, vmax, title, fmt="{:.2f}", mark=None):
  from matplotlib.colors import LinearSegmentedColormap
  cmap = LinearSegmentedColormap.from_list("r", ramp)
  ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, origin="lower", aspect="auto")
  for i in range(M.shape[0]):
    for j in range(M.shape[1]):
      v = M[i, j] / vmax
      ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8.5, color="white" if v > 0.55 else INK)
  ax.set_xticks(range(len(xt)), xt)
  ax.set_yticks(range(len(yt)), yt)
  ax.grid(False)
  ax.set_title(title, loc="left")
  for s in ax.spines.values():
    s.set_visible(False)
  if mark is not None:
    i, j = mark
    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6, ls="--"))


def bins_mean(g, v, xedges, yedges, xd=0, yd=1):
  M = np.zeros((len(yedges) - 1, len(xedges) - 1))
  for i in range(len(yedges) - 1):
    for j in range(len(xedges) - 1):
      m = (g[:, yd] >= yedges[i]) & (g[:, yd] < yedges[i + 1] + (1e-6 if i == len(yedges) - 2 else 0)) & \
          (g[:, xd] >= xedges[j]) & (g[:, xd] < xedges[j + 1] + (1e-6 if j == len(xedges) - 2 else 0))
      M[i, j] = v[m].mean() if np.ndim(v) == 1 else v[m].sum()
  return M


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--phase2-root", default="runs/fr3_tanh_long")
  ap.add_argument("--safe-root", default="runs/safe_pick_main")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  setup_fonts()
  data = {}

  # ---- Phase 2 ----
  runs = phase2_runs(args.phase2_root)
  udr_xi = np.mean([r["returns"].mean(0) for r in runs["UDR"]], 0)
  worst = np.argsort(udr_xi)[: len(udr_xi) // 10]
  m1 = {k: {"return_cvar10": [low10(r["returns"].mean(0)) for r in v], "success_cvar10": [low10(r["success"].mean(0)) for r in v],
            "worst_success": [float(r["success"].mean(0)[worst].mean()) for r in v],
            "return_mean": [float(r["returns"].mean()) for r in v], "success_mean": [float(r["success"].mean()) for r in v]}
        for k, v in runs.items()}
  data["fig1"] = m1
  fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), gridspec_kw={"wspace": 0.35})
  bar_panel(axes[0], "Return CVaR10 (하위 10% ξ)", {k: m1[k]["return_cvar10"] for k in m1}, "{:.1f}", (0, 220))
  bar_panel(axes[1], "성공률 CVaR10 (하위 10% ξ)", {k: m1[k]["success_cvar10"] for k in m1}, "{:.2f}", (0, 1.05))
  bar_panel(axes[2], "최악 영역 성공률", {k: m1[k]["worst_success"] for k in m1}, "{:.2f}", (0, 1.05))
  fig.text(0.0, -0.06, "FR3 + Franka Hand PickCube (MuJoCo Warp), 학습 seed 3개(점), 막대 = 평균. ξ 1,024개(Sobol) × 평가 seed 4개. "
           "최악 영역 = UDR return 하위 10% ξ.", fontsize=7.5, color=INK2)
  save(fig, out, "fig1_fr3_tail_metrics")

  g = runs["UDR"][0]["grid"]
  medges, fedges = np.linspace(0.5, 6.0, 5), np.linspace(0.5, 1.25, 5)
  mt = [f"{a:.1f}–{b:.1f}" for a, b in zip(medges[:-1], medges[1:])]
  ft = [f"{a:.2f}–{b:.2f}" for a, b in zip(fedges[:-1], fedges[1:])]
  S = {k: bins_mean(g, np.mean([r["success"].mean(0) for r in runs[k]], 0), medges, fedges) for k in ("UDR", "RSDR")}
  data["fig2"] = {k: S[k].round(3).tolist() for k in S} | {"rows_friction": ft, "cols_mass": mt}
  fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"wspace": 0.28})
  for ax, k in zip(axes, ("UDR", "RSDR")):
    heat(ax, S[k], mt, ft, SEQ_BLUE, 1.0, f"{k} 성공률", mark=(0, 3))
    ax.set_xlabel("상자 질량 배율")
  axes[0].set_ylabel("패드 마찰계수")
  fig.text(0.0, -0.10, "학습 seed 3개 평균. 점선 칸 = 가장 무겁고 미끄러운 구간(시연 영상의 ξ: 질량 ×5.5, 마찰 0.6 포함). "
           "감쇠·kp(±10%)는 평균.", fontsize=7.5, color=INK2)
  save(fig, out, "fig2_fr3_success_heatmap")

  Q = []
  for r in runs["RSDR"]:
    lq = r["sampler_log_density"].astype(np.float64)
    q = np.exp(lq - lq.max())
    Q.append(bins_mean(g, (q / q.sum())[:, None], medges, fedges) * 100)
  Qm = np.mean(Q, 0)
  worst_mass = [float(np.exp(r["sampler_log_density"] - r["sampler_log_density"].max())[worst].sum()
                      / np.exp(r["sampler_log_density"] - r["sampler_log_density"].max()).sum()) for r in runs["RSDR"]]
  data["fig3"] = {"q_percent": Qm.round(2).tolist(), "q_mass_in_worst_region": worst_mass}
  fig, ax = plt.subplots(figsize=(4.6, 3.4))
  heat(ax, Qm, mt, ft, SEQ_ORANGE, max(25, Qm.max()), "RSDR 학습 분포 q의 확률 질량 (%)", fmt="{:.1f}", mark=(0, 3))
  ax.set_xlabel("상자 질량 배율")
  ax.set_ylabel("패드 마찰계수")
  fig.text(0.0, -0.08, f"마지막 sampler, 학습 seed 3개 평균. 균일 분포라면 칸당 6.25%. 최악 영역(ξ의 10%)의 q 질량 "
           f"{np.mean(worst_mass):.2f} (균일 0.10).", fontsize=7.5, color=INK2)
  save(fig, out, "fig3_fr3_sampler_q")

  # ---- Phase 3 SafePick long ----
  def trend(cfg):
    per = {}
    for d in sorted(glob.glob(f"{args.safe_root}/{cfg}/*/*_s*")):
      for f in glob.glob(f"{d}/eval/eval_*.npz"):
        it = int(Path(f).stem.split("_")[1])
        with np.load(f) as z:
          gg, s, c = z["grid"], z["success"].mean(0), z["costs"][:, :, 0].mean(0)
        corner = (gg[:, 0] >= 4.1667) & (gg[:, 1] <= 0.75)
        per.setdefault(it, []).append((float(s[corner].mean()), high10(c), float(c.mean())))
    its = sorted(i for i in per if len(per[i]) == 3)
    return its, np.array([[p[0] for p in per[i]] for i in its]), np.array([[p[1] for p in per[i]] for i in its]), np.array([[p[2] for p in per[i]] for i in its])

  T = {"UDR": trend("lag_udr_long"), "RSDR": trend("lag_rsdr_rewardscore_long")}
  data["fig4"] = {k: {"iters": v[0], "corner_success": v[1].round(4).tolist(), "drop_cvar10": v[2].round(3).tolist(),
                      "drop_mean": v[3].round(3).tolist()} for k, v in T.items()}
  fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"wspace": 0.28})
  for k in ("UDR", "RSDR"):
    its, cs, dc, _ = T[k]
    for ax, y in ((axes[0], cs), (axes[1], dc)):
      ax.fill_between(its, y.min(1), y.max(1), color=C[k], alpha=0.15, lw=0)
      ax.plot(its, y.mean(1), color=C[k], lw=2)
      ax.annotate(k, (its[-1], y.mean(1)[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9, fontweight="bold")
  axes[0].set_title("Corner(무겁고 미끄러운 상자) 성공률", loc="left")
  axes[1].set_title("낙하 비용 CVaR10 (상위 10% ξ, 낮을수록 좋음)", loc="left")
  for ax in axes:
    ax.set_xlabel("학습 iteration")
    ax.set_xlim(0, 5400)
  axes[0].legend(handles=[plt.Line2D([], [], color=C[k], lw=2, label=k) for k in ("UDR", "RSDR")], frameon=False, loc="upper left")
  fig.text(0.0, -0.06, "Safe pick (PPO-Lagrangian, 낙하 예산 5 / 테이블 접촉 예산 1), 선 = 학습 seed 3개 평균, 띠 = seed 최소–최대. "
           "RSDR = 보상 기반 위험민감 sampler.", fontsize=7.5, color=INK2)
  save(fig, out, "fig4_safe_pick_long_trend")

  # fig5: drop cost table at 5000
  def drop_table(cfg):
    Ms = []
    for f in sorted(glob.glob(f"{args.safe_root}/{cfg}/*/*_s*/eval/eval_5000.npz")):
      with np.load(f) as z:
        Ms.append(bins_mean(z["grid"], z["costs"][:, :, 0].mean(0), np.array([0.5, 2.3333, 4.1667, 6.0]), np.array([0.5, 0.75, 1.0, 1.25])))
    return np.mean(Ms, 0)

  D = {"UDR": drop_table("lag_udr_long"), "RSDR": drop_table("lag_rsdr_rewardscore_long")}
  data["fig5"] = {k: v.round(2).tolist() for k, v in D.items()}
  fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.3})
  vmax = max(v.max() for v in D.values())
  for ax, k in zip(axes, D):
    heat(ax, D[k], ["0.5–2.3", "2.3–4.2", "4.2–6.0"], ["0.50–0.75", "0.75–1.00", "1.00–1.25"], SEQ_ORANGE, vmax,
         f"{k}: 에피소드당 낙하 비용", fmt="{:.1f}")
    ax.set_xlabel("상자 질량 배율")
  axes[0].set_ylabel("패드 마찰계수")
  fig.text(0.0, -0.12, "5,000 iteration, 학습 seed 3개 평균(위반 step 수, 예산 5). UDR은 무거운 칸에 낙하가 몰리고, RSDR은 고르게 분산.",
           fontsize=7.5, color=INK2)
  save(fig, out, "fig5_safe_pick_drop_by_region")

  (out / "figures.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
  print(json.dumps({k: {m: {kk: np.round(np.mean(vv), 3) for kk, vv in d.items()} for m, d in data["fig1"].items()} for k in ["fig1"]}, default=float))
  print("fig3 worst mass", np.round(worst_mass, 3))


if __name__ == "__main__":
  main()

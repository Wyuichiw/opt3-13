import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def F_var2(x):
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * x1**2 + 3.0 * x2**2 + 2.0 * x1 * x2 - 4.0 * x1 + 3.0 * x2


def grad_var2(x):
    x1, x2 = float(x[0]), float(x[1])
    return np.array([4.0 * x1 + 2.0 * x2 - 4.0, 6.0 * x2 + 2.0 * x1 + 3.0], dtype=float)


def g1(x):
    # x1 - x2 >= 5  <=>  5 - x1 + x2 <= 0
    return 5.0 - float(x[0]) + float(x[1])


def grad_g1(x):
    return np.array([-1.0, 1.0], dtype=float)


def analytical_xr(r):
    A = np.array([[4.0 + 2.0 * r, 2.0 - 2.0 * r], [2.0 - 2.0 * r, 6.0 + 2.0 * r]], dtype=float)
    b = np.array([4.0 + 10.0 * r, -3.0 - 10.0 * r], dtype=float)
    return np.linalg.solve(A, b)


def penalty(F_func, gradF_func, cons, r):
    def Phi(x):
        return F_func(x) + r * sum(max(0.0, g(x)) ** 2 for g, _ in cons)

    def gradPhi(x):
        v = np.array(gradF_func(x), dtype=float)
        for g, gg in cons:
            s = max(0.0, g(x))
            if s > 0.0:
                v += 2.0 * r * s * np.array(gg(x), dtype=float)
        return v

    return Phi, gradPhi


def svenn_1d(phi, delta0=0.01):
    h_prev = 0.0
    f_prev = phi(h_prev)

    step = delta0
    h_curr = step
    f_curr = phi(h_curr)
    if f_curr >= f_prev:
        return 0.0, h_curr

    while True:
        step *= 2.0
        h_next = h_curr + step
        f_next = phi(h_next)
        if f_next >= f_curr:
            return h_prev, h_next
        h_prev, f_prev = h_curr, f_curr
        h_curr, f_curr = h_next, f_next


def golden_1d(phi, a, b, eps=1e-6):
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    one_minus_tau = 1.0 - tau

    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = phi(x1), phi(x2)

    while (b - a) > eps:
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = a + one_minus_tau * (b - a)
            f1 = phi(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = phi(x2)
    return (a + b) / 2.0


def line_search(F_func, x, d, delta0=0.01, eps=1e-6):
    nf_local = 0

    def phi(h):
        nonlocal nf_local
        nf_local += 1
        return F_func(x + h * d)

    a, b = svenn_1d(phi, delta0=delta0)
    h_star = golden_1d(phi, a, b, eps=eps)
    return h_star, nf_local


def fletcher_reeves(F_func, grad_func, x0, eps=0.01, restart_n=2, max_iter=2000):
    x = np.array(x0, dtype=float)
    g = grad_func(x)
    d = -g.copy()

    nf = 0
    ng = 1
    rows = []
    traj = [x.copy()]

    k = 0
    while k < max_iter:
        gnorm = float(np.linalg.norm(g, ord=2))
        if gnorm <= eps:
            break

        fx_disp = F_func(x)
        h, nf_ls = line_search(F_func, x, d, delta0=0.01, eps=1e-6)
        nf += nf_ls

        x_next = x + h * d
        fx_next_disp = F_func(x_next)
        g_new = grad_func(x_next)
        ng += 1

        beta = float(np.dot(g_new, g_new) / np.dot(g, g))
        if restart_n is not None and (k + 1) % restart_n == 0:
            beta = 0.0

        rows.append((k, x.copy(), fx_disp, g.copy(), gnorm, d.copy(), h, beta, fx_next_disp))
        d = -g_new + beta * d
        x = x_next
        g = g_new
        traj.append(x.copy())
        k += 1

    return {
        "x_star": x,
        "n": k,
        "nf": nf,
        "ng": ng,
        "rows": rows,
        "traj": np.array(traj),
    }


def sumt(F_func, gradF_func, cons, x0, r0=1.0, c=10.0, eps=0.01, max_outer=15):
    x = np.array(x0, dtype=float)
    r = float(r0)
    outer_rows = []
    r1_inner = None
    nf_total = 0
    ng_total = 0

    for k in range(1, max_outer + 1):
        x_start = x.copy()
        Phi, gradPhi = penalty(F_func, gradF_func, cons, r)
        res_in = fletcher_reeves(Phi, gradPhi, x_start, eps=eps, restart_n=2)

        x = res_in["x_star"]
        nf_total += res_in["nf"]
        ng_total += res_in["ng"]

        if k == 1:
            r1_inner = res_in

        g_val = max(0.0, cons[0][0](x))
        P_val = sum(max(0.0, g(x)) ** 2 for g, _ in cons)
        rP_val = r * P_val
        lam_est = 2.0 * r * g_val
        f_val = F_func(x)
        x_an = analytical_xr(r)

        outer_rows.append({
            "k": k,
            "r": r,
            "start": x_start,
            "n_in": res_in["n"],
            "nf_in": res_in["nf"],
            "ng_in": res_in["ng"],
            "x": x.copy(),
            "x_an": x_an,
            "F": f_val,
            "g": g_val,
            "rP": rP_val,
            "lam": lam_est,
            "nf_cum": nf_total,
            "ng_cum": ng_total,
        })

        if rP_val <= eps:
            break
        r *= c

    return outer_rows, r1_inner


def plot_penalty_trajectory(x0, x_unc, x_star, outer_rows, r1_inner, filename="penalty_trajectory.png"):
    x_pts = np.vstack([
        x0.reshape(1, 2),
        x_unc.reshape(1, 2),
        x_star.reshape(1, 2),
        np.array([row["x"] for row in outer_rows]),
    ])
    x1_min = min(float(np.min(x_pts[:, 0])), 0.5) - 0.8
    x1_max = max(float(np.max(x_pts[:, 0])), 5.5) + 0.8
    x2_min = min(float(np.min(x_pts[:, 1])), -6.5) - 0.6
    x2_max = max(float(np.max(x_pts[:, 1])), 0.5) + 0.8

    X1, X2 = np.meshgrid(np.linspace(x1_min, x1_max, 350), np.linspace(x2_min, x2_max, 350))
    Z = 2.0 * X1**2 + 3.0 * X2**2 + 2.0 * X1 * X2 - 4.0 * X1 + 3.0 * X2

    levels = sorted(list(np.geomspace(0.3, 65.0, 10) - 4.5))
    plt.figure(figsize=(9.5, 6.4))
    cs = plt.contour(X1, X2, Z, levels=levels, colors="slategray", alpha=0.6, linewidths=1.0)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    x1_line = np.linspace(x1_min, x1_max, 300)
    x2_line = x1_line - 5.0
    plt.fill_between(
        x1_line, x2_min, np.clip(x2_line, x2_min, x2_max),
        color="lightgreen", alpha=0.35,
        label=r"Допустима множина $\Omega: x_1 - x_2 \geq 5$"
    )
    plt.plot(x1_line, x2_line, color="darkgreen", linewidth=2.0, label=r"Межа $x_1 - x_2 = 5$")

    tr1 = r1_inner["traj"]
    plt.plot(tr1[:, 0], tr1[:, 1], "--", color="tab:orange", linewidth=1.6, label="Кроки Флетчера–Рівса ($r = 1$)")

    traj_out = np.vstack([x0.reshape(1, 2), np.array([row["x"] for row in outer_rows])])
    plt.plot(
        traj_out[:, 0], traj_out[:, 1], "-o", color="tab:blue", markersize=5.5, linewidth=2.0,
        label="Траєкторія $x(r)$ зовнішніх ітерацій"
    )

    plt.scatter([x0[0]], [x0[1]], color="black", s=65, zorder=6, label=f"Старт $x_{{(0)}}=({x0[0]:.0f}; {x0[1]:.0f})$")
    plt.scatter([x_unc[0]], [x_unc[1]], color="crimson", s=70, zorder=6, label="Безумовний мінімум $(1.5; -1.0)$")
    plt.scatter(
        [x_star[0]], [x_star[1]], color="darkgreen", s=95, marker="*", zorder=7,
        label=f"Умовний мінімум $x^*=({x_star[0]:.3f}; {x_star[1]:.3f})$"
    )

    plt.xlim(x1_min, x1_max)
    plt.ylim(x2_min, x2_max)
    plt.title("Метод зовнішніх штрафних функцій: лінії рівня та траєкторія $x(r)$ (ЛР 11, Варіант 2)")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8.2)
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_violation_log(outer_rows, lam_exact, filename="penalty_violation_log.png"):
    rs = np.array([row["r"] for row in outer_rows], dtype=float)
    gs = np.array([max(row["g"], 1e-12) for row in outer_rows], dtype=float)
    g_theory = lam_exact / (2.0 * rs)

    plt.figure(figsize=(8.5, 5.2))
    plt.loglog(rs, gs, "-o", linewidth=2.2, markersize=7, color="tab:blue", label="Фактичне порушення $g(x(r))$")
    plt.loglog(rs, g_theory, "--", linewidth=1.8, color="tab:red", label=r"Асимптотика $\lambda / (2r)$")
    plt.title("Залежність порушення обмеження $g(x(r))$ від коефіцієнта штрафу $r$ (log-log)")
    plt.xlabel("Коефіцієнт штрафу $r$")
    plt.ylabel("Порушення $g(x(r))$")
    plt.grid(True, which="both", alpha=0.35)
    plt.legend()
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    x0 = np.array([5.0, -6.0], dtype=float)
    x_unc = np.array([1.5, -1.0], dtype=float)
    x_star_exact = np.array([41.0 / 14.0, -29.0 / 14.0], dtype=float)
    F_star_exact = -1.0 / 28.0
    lam_exact = 25.0 / 7.0
    cons = [(g1, grad_g1)]

    outer_rows, r1_inner = sumt(F_var2, grad_var2, cons, x0, r0=1.0, c=10.0, eps=0.01)

    print("1. ПОВНИЙ ПРОТОКОЛ ВНУТРІШНЬОЇ ЗАДАЧІ ДЛЯ r = 1 (ФЛЕТЧЕР–РІВС)")
    print(f"{'k':<3} | {'x_(k)':<18} | {'Phi_1(x)':<11} | {'||grad Phi||':<12} | {'h_k':<9} | {'beta':<9} | {'Phi_1(x_next)'}")
    print("-" * 92)
    for rk, rx, rfx, rg, rgn, rd, rh, rbeta, rfxn in r1_inner["rows"]:
        print(
            f"{rk:<3} | ({rx[0]:>7.4f}; {rx[1]:>7.4f}) | {rfx:<11.5f} | {rgn:<12.5f} | "
            f"{rh:<9.6f} | {rbeta:<9.5f} | {rfxn:<11.5f}"
        )
    print(
        f"=> Внутрішній розв'язок при r=1: x(1) = ({r1_inner['x_star'][0]:.6f}; {r1_inner['x_star'][1]:.6f}), "
        f"ітерацій = {r1_inner['n']}, N_Phi = {r1_inner['nf']}, N_grad = {r1_inner['ng']}\n"
    )

    print("2. ПРОТОКОЛ ЗОВНІШНІХ ІТЕРАЦІЙ (r0 = 1, c = 10, eps = 0.01)")
    print(
        f"{'k':<2} | {'r':<7} | {'Ітер.ФР':<7} | {'N_Phi':<5} | {'N_g':<4} | {'x(r) чисельне':<20} | "
        f"{'x(r) аналіт.':<20} | {'F(x(r))':<9} | {'g(x(r))':<9} | {'r*P':<9} | {'2r*g->lam':<9} | {'N_Phi сум'}"
    )
    print("-" * 145)
    for row in outer_rows:
        xc, xa = row["x"], row["x_an"]
        print(
            f"{row['k']:<2} | {row['r']:<7g} | {row['n_in']:<7} | {row['nf_in']:<5} | {row['ng_in']:<4} | "
            f"({xc[0]:>8.5f}; {xc[1]:>8.5f}) | ({xa[0]:>8.5f}; {xa[1]:>8.5f}) | "
            f"{row['F']:<9.5f} | {row['g']:<9.6f} | {row['rP']:<9.6f} | {row['lam']:<9.4f} | {row['nf_cum']}"
        )
    print("-" * 145)
    last = outer_rows[-1]
    print(
        f"Точний умовний мінімум: x* = ({x_star_exact[0]:.6f}; {x_star_exact[1]:.6f}), "
        f"F* = {F_star_exact:.6f}, lambda = {lam_exact:.6f}"
    )
    print(
        f"Чисельний результат (r={last['r']:g}): x = ({last['x'][0]:.6f}; {last['x'][1]:.6f}), "
        f"F = {last['F']:.6f}, порушення g = {last['g']:.6f}, N_Phi разом = {last['nf_cum']}, N_grad = {last['ng_cum']}\n"
    )

    x_fin = last["x"]
    g_fin = g1(x_fin)
    gg_fin = grad_g1(x_fin)
    x_proj = x_fin - (g_fin / float(np.dot(gg_fin, gg_fin))) * gg_fin

    Phi_1e6, gradPhi_1e6 = penalty(F_var2, grad_var2, cons, 1e6)
    res_direct_1e6 = fletcher_reeves(Phi_1e6, gradPhi_1e6, x0, eps=0.01, restart_n=2)

    print("3. ДОШЛІФОВУВАННЯ ПРОЄКЦІЄЮ ТА ПОРІВНЯННЯ З r = 10^6 ОДРАЗУ ЗІ СТАРТУ")
    print(f"{'Спосіб':<36} | {'x (x1; x2)':<22} | {'g (поруш.)':<11} | {'F(x)':<10} | {'Ітер. ФР':<8} | {'N_Phi'}")
    print("-" * 105)
    lbl_sumt = f"Зупинка SUMT (r = {last['r']:g})"
    total_fr_iters = sum(r["n_in"] for r in outer_rows)
    print(
        f"{lbl_sumt:<36} | ({x_fin[0]:>9.6f}; {x_fin[1]:>9.6f}) | "
        f"{g_fin:<11.6f} | {F_var2(x_fin):<10.6f} | {total_fr_iters:<8} | {last['nf_cum']}"
    )
    print(
        f"{'+ проєкція на межу x1 - x2 = 5':<36} | ({x_proj[0]:>9.6f}; {x_proj[1]:>9.6f}) | "
        f"{max(0.0, g1(x_proj)):<11.6f} | {F_var2(x_proj):<10.6f} | {'+0':<8} | {'+0'}"
    )
    xd = res_direct_1e6["x_star"]
    print(
        f"{'Одразу r = 10^6 зі старту x_(0)':<36} | ({xd[0]:>9.6f}; {xd[1]:>9.6f}) | "
        f"{max(0.0, g1(xd)):<11.6f} | {F_var2(xd):<10.6f} | {res_direct_1e6['n']:<8} | {res_direct_1e6['nf']}"
    )
    lbl_exact = "Точний аналітичний розв'язок"
    print(
        f"{lbl_exact:<36} | ({x_star_exact[0]:>9.6f}; {x_star_exact[1]:>9.6f}) | "
        f"{0.0:<11.6f} | {F_star_exact:<10.6f} | {'-':<8} | {'-'}"
    )
    print("-" * 105)

    p1 = plot_penalty_trajectory(x0, x_unc, x_star_exact, outer_rows, r1_inner)
    p2 = plot_violation_log(outer_rows, lam_exact)
    print(f"Графіки збережено у:\n  {p1}\n  {p2}")
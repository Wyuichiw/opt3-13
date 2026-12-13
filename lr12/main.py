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



def line_search_bounded(phi_raw, hmax, delta0=0.01, eps=1e-6):
    nf_local = 0

    def phi(t):
        nonlocal nf_local
        if t < 0.0 or t > hmax:
            return float("inf")
        nf_local += 1
        return phi_raw(t)

   
    h_prev = 0.0
    f_prev = phi(h_prev)

    step = min(delta0, hmax) if math.isfinite(hmax) else delta0
    if step <= 0.0:
        return 0.0, nf_local

    h_curr = step
    f_curr = phi(h_curr)

    if math.isinf(f_curr) or f_curr >= f_prev:
        a, b = 0.0, h_curr
    else:
        while True:
            step *= 2.0
            h_next = h_curr + step
            if math.isfinite(hmax) and h_next >= hmax:
                f_edge = phi(hmax)
                if f_edge < f_curr:
                    # Мінімум або на паркані, або між h_curr і hmax
                    a, b = h_curr, hmax
                else:
                    a, b = h_prev, hmax
                break
            f_next = phi(h_next)
            if f_next >= f_curr:
                a, b = h_prev, h_next
                break
            h_prev, f_prev = h_curr, f_curr
            h_curr, f_curr = h_next, f_next

 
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

    h_star = (a + b) / 2.0
    
    if math.isfinite(hmax) and abs(h_star - hmax) < 2.0 * eps:
        if phi(hmax) <= phi(h_star):
            h_star = hmax
    return h_star, nf_local



def rosen(F_func, gradF_func, A, b, x0, eps=0.01, max_iter=100):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)

    traj = [x.copy()]
    rows = []
    nf_total = 0
    ng_total = 0
    projected_start = None


    g0 = A @ x - b
    if (g0 > 1e-9).any():
        j_viol = int(np.argmax(g0))
        aj = A[j_viol]
        x = x - (g0[j_viol] / float(aj @ aj)) * aj
        projected_start = x.copy()
        traj.append(x.copy())

    I = [j for j in range(len(b)) if abs(float(A[j] @ x - b[j])) < 1e-7]

    k = 0
    u_final = np.array([])
    while k < max_iter:
        gr = gradF_func(x)
        ng_total += 1

        if I:
            AI = A[I]
            P = np.eye(len(x)) - AI.T @ np.linalg.solve(AI @ AI.T, AI)
        else:
            AI = np.empty((0, len(x)))
            P = np.eye(len(x))

        d = -P @ gr
        d_norm = float(np.linalg.norm(d, ord=2))

        if d_norm <= eps:
            if I:
                u = -np.linalg.solve(AI @ AI.T, AI @ gr)
            else:
                u = np.array([])

            if len(u) == 0 or (u >= -1e-9).all():
                u_final = u
                rows.append({
                    "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
                    "hmax": None, "h": None, "x_next": x.copy(),
                    "F": F_func(x), "nf_step": 0, "note": f"СТОП (u = {np.round(u, 4)})"
                })
                break
            else:
                idx_drop = int(np.argmin(u))
                j_drop = I[idx_drop]
                rows.append({
                    "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
                    "hmax": None, "h": None, "x_next": x.copy(),
                    "F": F_func(x), "nf_step": 0, "note": f"відпускаємо стіну {j_drop + 1} (u={u[idx_drop]:.3f})"
                })
                I.remove(j_drop)
                continue

        # Паркан h_max
        hmax = math.inf
        jhit = None
        for j in range(len(b)):
            if j not in I:
                ad = float(A[j] @ d)
                if ad > 1e-12:
                    hj = float(b[j] - A[j] @ x) / ad
                    if hj < hmax:
                        hmax = hj
                        jhit = j

     
        h, nf_ls = line_search_bounded(lambda t: F_func(x + t * d), hmax, delta0=0.01, eps=1e-6)
        nf_total += nf_ls

        x_next = x + h * d
        note = ""
        hit_wall = jhit is not None and abs(h - hmax) < 1e-7
        if hit_wall:
            I.append(jhit)
            note = f"паркан -> додали стіну {jhit + 1}"

        rows.append({
            "k": k, "x": x.copy(), "I": list(I[:-1] if hit_wall else I),
            "d": d.copy(), "hmax": hmax, "h": h,
            "x_next": x_next.copy(), "F": F_func(x_next),
            "nf_step": nf_ls, "note": note
        })

        x = x_next
        traj.append(x.copy())
        k += 1

    return {
        "x_star": x,
        "f_star": F_func(x),
        "u": u_final,
        "I": I,
        "steps": k,
        "nf": nf_total,
        "ng": ng_total,
        "proj_start": projected_start,
        "traj": np.array(traj),
        "rows": rows,
    }


def print_rosen_protocol(res, title):
    print(title)
    if res["proj_start"] is not None:
        ps = res["proj_start"]
        print(f"  Крок 0 (проєкція недопустимого старту): x_(0) -> ({ps[0]:.6f}; {ps[1]:.6f})")
    print(
        f"{'k':<2} | {'x_(k)':<18} | {'I':<8} | {'d = -P*gradF':<19} | {'h_max':<9} | "
        f"{'h':<9} | {'F(x_next)':<10} | {'NF':<4} | {'Примітка'}"
    )
    print("-" * 124)
    for r in res["rows"]:
        i_str = "{" + ",".join(str(idx + 1) for idx in r["I"]) + "}" if r["I"] else "empty"
        hmax_str = "-" if r["hmax"] is None else ("inf" if math.isinf(r["hmax"]) else f"{r['hmax']:.5f}")
        h_str = "-" if r["h"] is None else f"{r['h']:.6f}"
        print(
            f"{r['k']:<2} | ({r['x'][0]:>7.4f}; {r['x'][1]:>7.4f}) | {i_str:<8} | "
            f"({r['d'][0]:>7.3f}; {r['d'][1]:>8.3f}) | {hmax_str:<9} | {h_str:<9} | "
            f"{r['F']:<10.5f} | {r['nf_step']:<4} | {r['note']}"
        )
    print("-" * 124)



def projected_gd_circle(F_func, gradF_func, x0, R=3.0, h=0.1, eps=0.01, max_iter=500):
    x = np.array(x0, dtype=float)
    ng = 0
    for k in range(1, max_iter + 1):
        g = gradF_func(x)
        ng += 1
        y = x - h * g
        norm_y = float(np.linalg.norm(y, ord=2))
        x_next = y * (R / norm_y) if norm_y < R else y
        if float(np.linalg.norm(x_next - x, ord=2)) <= eps:
            x = x_next
            return x, F_func(x), k, ng
        x = x_next
    return x, F_func(x), max_iter, ng



def plot_rosen_comparison(res1, res_alt, x_unc, x_star, filename="rosen_plot.png"):
    
    lr11_traj = np.array([
        [5.0, -6.0],
        [2.33333, -1.62500],
        [2.83334, -2.00001],
        [2.91796, -2.06431],
        [2.92755, -2.07066],
    ])

    all_pts = np.vstack([res1["traj"], res_alt["traj"], lr11_traj, x_unc.reshape(1, 2), x_star.reshape(1, 2)])
    x1_min = min(float(np.min(all_pts[:, 0])), 0.5) - 0.8
    x1_max = max(float(np.max(all_pts[:, 0])), 6.0) + 0.8
    x2_min = min(float(np.min(all_pts[:, 1])), -6.5) - 0.6
    x2_max = max(float(np.max(all_pts[:, 1])), 0.5) + 0.8

    X1, X2 = np.meshgrid(np.linspace(x1_min, x1_max, 350), np.linspace(x2_min, x2_max, 350))
    Z = 2.0 * X1**2 + 3.0 * X2**2 + 2.0 * X1 * X2 - 4.0 * X1 + 3.0 * X2
    levels = sorted(list(np.geomspace(0.3, 65.0, 10) - 4.5))

    plt.figure(figsize=(9.6, 6.4))
    cs = plt.contour(X1, X2, Z, levels=levels, colors="slategray", alpha=0.6, linewidths=1.0)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    x1_line = np.linspace(x1_min, x1_max, 300)
    x2_line = x1_line - 5.0
    plt.fill_between(
        x1_line, x2_min, np.clip(x2_line, x2_min, x2_max),
        color="lightgreen", alpha=0.35, label=r"Допустима множина $\Omega_1: x_1 - x_2 \geq 5$"
    )
    plt.plot(x1_line, x2_line, color="darkgreen", linewidth=2.0, label=r"Стіна 1: $x_1 - x_2 = 5$")
    plt.axvline(2.0, color="olive", linestyle=":", linewidth=1.8, label=r"Стіна 2: $x_1 = 2$")

    plt.plot(
        lr11_traj[:, 0], lr11_traj[:, 1], "--o", color="tab:blue", markersize=4.5, linewidth=1.6,
        label="ЛР 11: зовнішній штраф $x(r)$ (ззовні)"
    )
    plt.plot(
        res1["traj"][:, 0], res1["traj"][:, 1], "-s", color="tab:brown", markersize=5.5, linewidth=2.2,
        label=f"Розен, старт $(5; -6)$: {res1['steps']} кр., $N_F={res1['nf']}$"
    )
    plt.plot(
        res_alt["traj"][:, 0], res_alt["traj"][:, 1], "-^", color="tab:purple", markersize=5.5, linewidth=2.0,
        label=f"Розен, старт $(4; -2)$: {res_alt['steps']} кр., $N_F={res_alt['nf']}$"
    )

    plt.scatter([x_unc[0]], [x_unc[1]], color="crimson", s=70, zorder=6, label="Безумовний мінімум $(1.5; -1.0)$")
    plt.scatter(
        [x_star[0]], [x_star[1]], color="darkgreen", s=100, marker="*", zorder=7,
        label=f"Умовний мінімум $x^*=({x_star[0]:.3f}; {x_star[1]:.3f})$"
    )

    plt.xlim(x1_min, x1_max)
    plt.ylim(x2_min, x2_max)
    plt.title("Метод проєкції градієнта Розена проти методу штрафів ЛР 11 (Варіант 2)")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8.0)
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    x0 = np.array([5.0, -6.0], dtype=float)
    x0_alt = np.array([4.0, -2.0], dtype=float) 
    x_unc = np.array([1.5, -1.0], dtype=float)
    x_star_1 = np.array([41.0 / 14.0, -29.0 / 14.0], dtype=float)

    # Обмеження 1: -x1 + x2 <= -5
    A1 = np.array([[-1.0, 1.0]])
    b1 = np.array([-5.0])

    # Обмеження 1 + 2: -x1 + x2 <= -5, x1 <= 2
    A12 = np.array([[-1.0, 1.0], [1.0, 0.0]])
    b12 = np.array([-5.0, 2.0])

    
    res1 = rosen(F_var2, grad_var2, A1, b1, x0, eps=0.01)
    print_rosen_protocol(res1, "1. ПРОГІН 1: ОБМЕЖЕННЯ 1 (x1 - x2 >= 5), СТАРТ x_(0) = (5; -6)")
    g_at_x1 = grad_var2(res1["x_star"])
    rhs_1 = -A1[res1["I"]].T @ res1["u"]
    print(
        f"=> x* = ({res1['x_star'][0]:.6f}; {res1['x_star'][1]:.6f}), F* = {res1['f_star']:.6f}, "
        f"u = {res1['u'][0]:.6f}, кроків = {res1['steps']}, NF = {res1['nf']}, N_gradF = {res1['ng']}"
    )
    print(f"   Перевірка grad F = -A^T u: grad F = ({g_at_x1[0]:.5f}; {g_at_x1[1]:.5f}), -A^T u = ({rhs_1[0]:.5f}; {rhs_1[1]:.5f})\n")

    
    res12 = rosen(F_var2, grad_var2, A12, b12, x0, eps=0.01)
    print_rosen_protocol(res12, "2. ПРОГІН 2: ОБМЕЖЕННЯ 1 + 2 (x1 - x2 >= 5, x1 <= 2), СТАРТ x_(0) = (5; -6)")
    g_at_x12 = grad_var2(res12["x_star"])
    rhs_12 = -A12[res12["I"]].T @ res12["u"]
    print(
        f"=> x* = ({res12['x_star'][0]:.6f}; {res12['x_star'][1]:.6f}), F* = {res12['f_star']:.6f}, "
        f"u = ({res12['u'][0]:.4f}; {res12['u'][1]:.4f}), кроків = {res12['steps']}, NF = {res12['nf']}, N_gradF = {res12['ng']}"
    )
    print(f"   Перевірка grad F = -A^T u: grad F = ({g_at_x12[0]:.5f}; {g_at_x12[1]:.5f}), -A^T u = ({rhs_12[0]:.5f}; {rhs_12[1]:.5f})\n")

  
    res_alt = rosen(F_var2, grad_var2, A1, b1, x0_alt, eps=0.01)
    print_rosen_protocol(res_alt, "3. ДРУГИЙ СТАРТ УСЕРЕДИНІ OMEGA_1: x_(0) = (4; -2)")
    print(
        f"=> x* = ({res_alt['x_star'][0]:.6f}; {res_alt['x_star'][1]:.6f}), F* = {res_alt['f_star']:.6f}, "
        f"u = {res_alt['u'][0]:.6f}, кроків = {res_alt['steps']}, NF = {res_alt['nf']}, N_gradF = {res_alt['ng']}\n"
    )

 
    print("=" * 110)
    print("4. ПОРІВНЯННЯ МЕТОДУ ПРОЄКЦІЇ ГРАДІЄНТА (ЛР 12) З МЕТОДОМ ШТРАФІВ (ЛР 11)")
    print("=" * 110)
    print(f"{'Метод / Задача':<34} | {'Ітер.':<6} | {'NF':<5} | {'N_grad':<6} | {'Відповідь (x1; x2)':<20} | {'Поруш. g':<9} | {'lambda'}")
    print("-" * 110)
    print(f"{'ЛР 11: Зовн. штраф (1 обм.)':<34} | {'4':<6} | {'390':<5} | {'17':<6} | {'( 2.92755; -2.07066)':<20} | {'0.001785':<9} | {'3.5699'}")
    print(f"{'ЛР 11: Лог-бар\'єр (1 обм.)':<34} | {'4':<6} | {'466':<5} | {'19':<6} | {'( 2.93018; -2.07262)':<20} | {'-0.00280':<9} | {'3.5754'}")
    print(
        f"{'ЛР 12: Розен (1 обм., старт 5;-6)':<34} | {res1['steps']:<6} | {res1['nf']:<5} | {res1['ng']:<6} | "
        f"({res1['x_star'][0]:>8.5f}; {res1['x_star'][1]:>8.5f}) | {0.0:<9.6f} | {res1['u'][0]:.4f}"
    )
    print(
        f"{'ЛР 12: Розен (1 обм., старт 4;-2)':<34} | {res_alt['steps']:<6} | {res_alt['nf']:<5} | {res_alt['ng']:<6} | "
        f"({res_alt['x_star'][0]:>8.5f}; {res_alt['x_star'][1]:>8.5f}) | {0.0:<9.6f} | {res_alt['u'][0]:.4f}"
    )
    print("-" * 110)
    print(f"{'ЛР 11: Зовн. штраф (2 обм.)':<34} | {'5':<6} | {'647':<5} | {'30':<6} | {'( 2.00065; -2.99880)':<20} | {'0.000649':<9} | {'10.99; 12.99'}")
    print(
        f"{'ЛР 12: Розен (2 обм., старт 5;-6)':<34} | {res12['steps']:<6} | {res12['nf']:<5} | {res12['ng']:<6} | "
        f"({res12['x_star'][0]:>8.5f}; {res12['x_star'][1]:>8.5f}) | {0.0:<9.6f} | {res12['u'][0]:.2f}; {res12['u'][1]:.2f}"
    )
    print("=" * 110 + "\n")

   
    print("5. БОНУС (П. 8): ПРОЄКЦІЯ ТОЧКИ НА КОЛО x1^2 + x2^2 >= 9 (R = 3, h = 0.1, eps = 0.01)")
    for lbl, st in [("Старт ( 5; -6)", [5.0, -6.0]), ("Старт (-5;  6)", [-5.0, 6.0])]:
        xc, fc, kc, ngc = projected_gd_circle(F_var2, grad_var2, st, R=3.0, h=0.1, eps=0.01)
        print(
            f"  {lbl}: ітер. = {kc:<3}, N_gradF = {ngc:<3}, x* = ({xc[0]:.5f}; {xc[1]:.5f}), "
            f"||x*|| = {np.linalg.norm(xc):.5f}, F(x*) = {fc:.5f}"
        )

    p_out = plot_rosen_comparison(res1, res_alt, x_unc, x_star_1)
    print(f"\nГрафік збережено у {p_out}")
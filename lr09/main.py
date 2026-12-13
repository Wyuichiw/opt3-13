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


H_VAR2 = np.array([[4.0, 2.0], [2.0, 6.0]], dtype=float)



def F_rosen(x):
    x1, x2 = float(x[0]), float(x[1])
    return (1.0 - x1) ** 2 + 100.0 * (x2 - x1**2) ** 2


def grad_rosen(x):
    x1, x2 = float(x[0]), float(x[1])
    df1 = -2.0 * (1.0 - x1) - 400.0 * x1 * (x2 - x1**2)
    df2 = 200.0 * (x2 - x1**2)
    return np.array([df1, df2], dtype=float)



def svenn_1d(phi, delta0=0.01):
    """Локалізація мінімуму вздовж напрямку спуску (h >= 0)."""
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
    f1 = phi(x1)
    f2 = phi(x2)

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



def spherical_lr8(F_func, grad_func, x0, h0=1.0, eps=0.01, h_min=1e-10, max_iter=5000):
    x = np.array(x0, dtype=float)
    fx = F_func(x)
    nf, ng = 1, 0
    h = float(h0)
    traj = [x.copy()]
    n_iter = 0

    for k in range(1, max_iter + 1):
        g = grad_func(x)
        ng += 1
        gnorm = float(np.linalg.norm(g, ord=2))
        if gnorm <= eps:
            break
        d = -g / gnorm
        while True:
            xb = x + h * d
            fb = F_func(xb)
            nf += 1
            if fb < fx:
                break
            h /= 2.0
            if h < h_min:
                break
        if h < h_min:
            break
        x, fx = xb, fb
        traj.append(x.copy())
        n_iter = k

    return {"x_star": x, "f_star": fx, "n": n_iter, "nf": nf, "ng": ng, "traj": np.array(traj)}



def fletcher_reeves(F_func, grad_func, x0, eps=0.01, restart_n=2, use_beta=True, max_iter=5000):
    x = np.array(x0, dtype=float)
    g = grad_func(x)
    d = -g.copy()

    nf = 0
    ng = 1
    traj = [x.copy()]
    rows = []
    checks_data = {}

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

        if use_beta:
            beta = float(np.dot(g_new, g_new) / np.dot(g, g))
            if restart_n is not None and (k + 1) % restart_n == 0:
                beta = 0.0
        else:
            beta = 0.0

        d_next = -g_new + beta * d

        if k == 0:
            checks_data = {
                "x0": x.copy(),
                "g0": g.copy(),
                "d0": d.copy(),
                "h0": h,
                "x1": x_next.copy(),
                "g1": g_new.copy(),
                "d1": d_next.copy(),
            }

        rows.append((k, x.copy(), fx_disp, g.copy(), gnorm, d.copy(), h, beta, fx_next_disp))

        x = x_next
        g = g_new
        d = d_next
        traj.append(x.copy())
        k += 1

    return {
        "x_star": x,
        "f_star": F_func(x),
        "n": k,
        "nf": nf,
        "ng": ng,
        "traj": np.array(traj),
        "rows": rows,
        "checks": checks_data,
    }


def plot_three_trajectories(x0, x_exact, res_sph, res_ag, res_fr, filename="trajectories_lr09.png"):
    all_pts = np.vstack([res_sph["traj"], res_ag["traj"], res_fr["traj"], x_exact.reshape(1, 2)])
    x1_min = min(float(np.min(all_pts[:, 0])), x_exact[0]) - 0.8
    x1_max = max(float(np.max(all_pts[:, 0])), x_exact[0]) + 0.8
    x2_min = min(float(np.min(all_pts[:, 1])), x_exact[1]) - 0.8
    x2_max = max(float(np.max(all_pts[:, 1])), x_exact[1]) + 0.8

    X1, X2 = np.meshgrid(np.linspace(x1_min, x1_max, 300), np.linspace(x2_min, x2_max, 300))
    Z = 2.0 * X1**2 + 3.0 * X2**2 + 2.0 * X1 * X2 - 4.0 * X1 + 3.0 * X2

    f_min_val = F_var2(x_exact)
    f_start_val = F_var2(x0)
    levels = np.geomspace(0.2, f_start_val - f_min_val, 10) + f_min_val

    plt.figure(figsize=(9.5, 6.2))
    cs = plt.contour(X1, X2, Z, levels=sorted(levels), colors="slategray", alpha=0.6, linewidths=1.0)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    plt.plot(
        res_sph["traj"][:, 0], res_sph["traj"][:, 1], "-o", markersize=4, linewidth=1.6,
        color="tab:blue", label=f"Сферична з дробленням (ЛР 8): n={res_sph['n']}"
    )
    plt.plot(
        res_ag["traj"][:, 0], res_ag["traj"][:, 1], "--s", markersize=4.5, linewidth=1.8,
        color="tab:purple", label=f"Антиградієнт + точний пошук: n={res_ag['n']}"
    )
    plt.plot(
        res_fr["traj"][:, 0], res_fr["traj"][:, 1], "-^", markersize=6, linewidth=2.2,
        color="tab:green", label=f"Флетчер–Рівс: n={res_fr['n']}"
    )

    plt.scatter([x0[0]], [x0[1]], color="black", s=70, zorder=6, label=f"Старт $x_{{(0)}}=({x0[0]:.0f}; {x0[1]:.0f})$")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=85, zorder=7, label=f"Точний мінімум $x^*=({x_exact[0]:.1f}; {x_exact[1]:.1f})$")

    plt.title("Лінії рівня $F(x_1, x_2)$ та три траєкторії спуску (ЛР 9, Варіант 2)")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    x0 = np.array([5.0, -6.0], dtype=float)
    x_exact = np.array([1.5, -1.0], dtype=float)
    eps = 0.01

   
    g0 = grad_var2(x0)
    d0 = -g0
    h_exact_0 = float(-np.dot(g0, d0) / (d0 @ H_VAR2 @ d0))
    h_num_0, nf_ls_0 = line_search(F_var2, x0, d0, delta0=0.01, eps=1e-6)

    print("1. ПЕРЕВІРКА ЛІНІЙНОГО ПОШУКУ НА ПЕРШОМУ КРОЦІ")
    print(f"Аналітичне h* = -<grad F, d> / (d^T H d) = {h_exact_0:.6f}")
    print(f"Чисельне   h0 (Свенн + золотий до 1e-6)  = {h_num_0:.6f} (NF пошуку = {nf_ls_0})")
    print(f"Різниця |h0 - h*| = {abs(h_num_0 - h_exact_0):.2e}\n")

    # 2. Основний прогін Флетчера-Рівса (перезапуск кожні n = 2)
    res_fr = fletcher_reeves(F_var2, grad_var2, x0, eps=eps, restart_n=2, use_beta=True)

    print("2. МЕТОД ФЛЕТЧЕРА–РІВСА (ВАРІАНТ 2, eps = 0.01, перезапуск кожні n = 2)")
    print(
        f"{'k':<3} | {'x_(k)':<18} | {'F(x_(k))':<11} | {'grad F(x_(k))':<19} | "
        f"{'||g||_2':<9} | {'d_(k)':<19} | {'h_k':<9} | {'beta_(k+1)':<10} | {'F(x_(k+1))'}"
    )
    print("-" * 138)
    for rk, rx, rfx, rg, rgn, rd, rh, rbeta, rfxn in res_fr["rows"]:
        print(
            f"{rk:<3} | ({rx[0]:>7.4f}; {rx[1]:>7.4f}) | {rfx:<11.5f} | ({rg[0]:>7.3f}; {rg[1]:>8.3f}) | "
            f"{rgn:<9.4f} | ({rd[0]:>7.3f}; {rd[1]:>8.3f}) | {rh:<9.6f} | {rbeta:<10.6f} | {rfxn:<11.6f}"
        )
    xs = res_fr["x_star"]
    print("-" * 138)
    print(
        f"=> x* = ({xs[0]:.6f}; {xs[1]:.6f}), F(x*) = {res_fr['f_star']:.6f}, "
        f"||x* - x_точн||_2 = {np.linalg.norm(xs - x_exact):.2e}, "
        f"ітерацій n = {res_fr['n']}, NF = {res_fr['nf']}, N_gradF = {res_fr['ng']}\n"
    )

    # 3. Три обов'язкові перевірки (слайд 12)
    chk = res_fr["checks"]
    c1 = float(np.dot(chk["g1"], chk["d0"]))
    c2 = float(chk["d1"] @ H_VAR2 @ chk["d0"])
    c3 = float(np.dot(chk["g1"], chk["d1"]))
    print("3. ТРИ ПЕРЕВІРКИ ПІСЛЯ 1-Ї ІТЕРАЦІЇ (СЛАЙД 12)")
    print(f"  1) Перпендикулярність <grad F(x_(1)), d_(0)> = {c1:.2e}  (має бути ~0)")
    print(f"  2) Спряженість        d_(1)^T * H * d_(0)    = {c2:.2e}  (має бути ~0)")
    print(f"  3) Напрямок спуску    <grad F(x_(1)), d_(1)> = {c3:.6f}  (має бути < 0)\n")

    # 4. Антиградієнт + точний пошук (beta = 0 завжди) та Сферична метрика ЛР 8
    res_ag = fletcher_reeves(F_var2, grad_var2, x0, eps=eps, restart_n=None, use_beta=False)
    res_sph = spherical_lr8(F_var2, grad_var2, x0, h0=1.0, eps=eps)

    print("4. АНТИГРАДІЄНТ + ТОЧНИЙ ПОШУК (beta = 0 ЗАВЖДИ)")
    print(f"Ітерацій n = {res_ag['n']}, NF = {res_ag['nf']}, N_gradF = {res_ag['ng']}, x* = ({res_ag['x_star'][0]:.6f}; {res_ag['x_star'][1]:.6f})")
    if len(res_ag["rows"]) >= 2:
        d_prev = res_ag["rows"][0][5]
        d_curr = res_ag["rows"][1][5]
        cos_ang = float(np.dot(d_prev, d_curr) / (np.linalg.norm(d_prev) * np.linalg.norm(d_curr)))
        print(f"Перевірка перпендикулярності кроків: cos(d_(0), d_(1)) = {cos_ang:.2e} (кут ~90°)\n")

    # 5. Функція Розенброка зі старту (-1.2; 1)
    x0_ros = np.array([-1.2, 1.0], dtype=float)
    res_ros_sph = spherical_lr8(F_rosen, grad_rosen, x0_ros, h0=1.0, eps=eps, max_iter=5000)
    res_ros_fr_rst = fletcher_reeves(F_rosen, grad_rosen, x0_ros, eps=eps, restart_n=2, use_beta=True, max_iter=5000)
    res_ros_fr_no = fletcher_reeves(F_rosen, grad_rosen, x0_ros, eps=eps, restart_n=None, use_beta=True, max_iter=5000)

    # 6. Зведена таблиця
    print("=" * 102)
    print("5. ЗВЕДЕНА ТАБЛИЦЯ (ВАРІАНТ 2 ТА ФУНКЦІЯ РОЗЕНБРОКА, eps = 0.01)")
    print("=" * 102)
    print(f"{'Задача / Метод':<42} | {'n':<6} | {'NF':<7} | {'N_gradF':<8} | {'Разом':<7} | {'F(x*)'}")
    print("-" * 102)
    for label, r in [
        ("Варіант 2: Сферична з дробленням (ЛР 8)", res_sph),
        ("Варіант 2: Антиградієнт + точний пошук", res_ag),
        ("Варіант 2: Флетчер–Рівс (перезапуск n=2)", res_fr),
        ("Розенброк: Сферична з дробленням (ЛР 8)", res_ros_sph),
        ("Розенброк: Флетчер–Рівс (перезапуск n=2)", res_ros_fr_rst),
        ("Розенброк: Флетчер–Рівс (без перезапуску)", res_ros_fr_no),
    ]:
        print(
            f"{label:<42} | {r['n']:<6} | {r['nf']:<7} | {r['ng']:<8} | "
            f"{r['nf'] + r['ng']:<7} | {r['f_star']:.2e}"
        )
    print("=" * 102)

    saved_path = plot_three_trajectories(x0, x_exact, res_sph, res_ag, res_fr)
    print(f"Графік із трьома траєкторіями збережено у {saved_path}")
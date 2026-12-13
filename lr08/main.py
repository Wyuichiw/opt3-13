from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def F(x):
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * x1**2 + 3.0 * x2**2 + 2.0 * x1 * x2 - 4.0 * x1 + 3.0 * x2


def grad_F(x):
    x1, x2 = float(x[0]), float(x[1])
    df1 = 4.0 * x1 + 2.0 * x2 - 4.0
    df2 = 6.0 * x2 + 2.0 * x1 + 3.0
    return np.array([df1, df2], dtype=float)


def check_partial_derivatives(points, h=1e-5):
    print("1. ЧИСЕЛЬНА ПЕРЕВІРКА ЧАСТИННИХ ПОХІДНИХ (h = 1e-5)")
    print(
        f"{'Точка (x1; x2)':<15} | {'dF/dx1 аналіт.':<14} | {'dF/dx1 чисел.':<14} | {'|err1|':<9} | "
        f"{'dF/dx2 аналіт.':<14} | {'dF/dx2 чисел.':<14} | {'|err2|'}"
    )
    print("-" * 112)
    for pt in points:
        p = np.array(pt, dtype=float)
        g_an = grad_F(p)
        e1 = np.array([1.0, 0.0])
        e2 = np.array([0.0, 1.0])
        df1_num = (F(p + h * e1) - F(p - h * e1)) / (2.0 * h)
        df2_num = (F(p + h * e2) - F(p - h * e2)) / (2.0 * h)
        print(
            f"({p[0]:>5.2f}; {p[1]:>5.2f}) | {g_an[0]:<14.6f} | {df1_num:<14.6f} | {abs(g_an[0] - df1_num):<9.2e} | "
            f"{g_an[1]:<14.6f} | {df2_num:<14.6f} | {abs(g_an[1] - df2_num):<9.2e}"
        )
    print()


def direction(g, metric):
    if metric == "sphere":
        norm = np.linalg.norm(g, ord=2)
        if norm == 0.0:
            return np.zeros_like(g)
        return -g / norm
    elif metric == "cube":
        return -np.sign(g)
    elif metric == "octa":
        j = int(np.argmax(np.abs(g)))
        d = np.zeros_like(g)
        d[j] = -np.sign(g[j])
        return d
    else:
        raise ValueError(f"Невідома метрика: {metric}")


def check_descent_directions(x0):
    g0 = grad_F(x0)
    print(f"2. ПЕРЕВІРКА НАПРЯМКІВ СПУСКУ У СТАРТОВІЙ ТОЧЦІ x0 = ({x0[0]}; {x0[1]}), grad F(x0) = ({g0[0]:.2f}; {g0[1]:.2f})")
    for m_name, m_key in [("Сферична (L2)", "sphere"), ("Кубічна (L_inf)", "cube"), ("Октаедрична (L1)", "octa")]:
        d0 = direction(g0, m_key)
        dot_val = float(np.dot(g0, d0))
        print(f"  {m_name:<18}: d = ({d0[0]:>8.4f}; {d0[1]:>8.4f}), <grad F, d> = {dot_val:>10.4f} {'< 0 (OK)' if dot_val < 0 else 'ПОМИЛКА'}")
        assert dot_val < 0, f"Скалярний добуток <grad F, d> не від'ємний для метрики {m_key}"
    print()


def gradient_metric_method(x0, h0, eps, metric, x_exact, h_min=1e-10, max_iter=5000, verbose=True):
    x = np.array(x0, dtype=float)
    fx = F(x)
    nf = 1
    ng = 0
    h = float(h0)

    trajectory = [x.copy()]
    rows = []
    n_iter = 0

    for k in range(1, max_iter + 1):
        g = grad_F(x)
        ng += 1
        g_norm = float(np.linalg.norm(g, ord=2))

        if g_norm <= eps:
            break

        d = direction(g, metric)
        splits = 0

        while True:
            xb = x + h * d
            fb = F(xb)
            nf += 1
            if fb < fx:
                break
            splits += 1
            h /= 2.0
            if h < h_min:
                if verbose:
                    print(f"Увага: крок h здрібнів менше h_min={h_min} на ітерації {k}.")
                break

        if h < h_min:
            break

        rows.append((k, x.copy(), fx, g.copy(), g_norm, d.copy(), h, splits, fb))
        x = xb.copy()
        fx = fb
        trajectory.append(x.copy())
        n_iter = k

    err_exact = float(np.linalg.norm(x - x_exact, ord=2))

    if verbose:
        title_map = {
            "sphere": "СФЕРИЧНА МЕТРИКА (L2)",
            "cube": "КУБІЧНА МЕТРИКА (L_inf)",
            "octa": "ОКТАЕДРИЧНА МЕТРИКА (L1)",
        }
        print(f"МЕТОД: {title_map[metric]} | h0 = {h0}, eps = {eps}")
        print(
            f"{'k':<3} | {'x^k (x1; x2)':<17} | {'F(x^k)':<11} | {'grad F (g1; g2)':<17} | "
            f"{'||g||_2':<9} | {'d (d1; d2)':<17} | {'h':<9} | {'Дробл.':<6} | {'F(x^(k+1))'}"
        )
        print("-" * 136)
        for rk, rx, rfx, rg, rgn, rd, rh, rspl, rfb in rows:
            print(
                f"{rk:<3} | ({rx[0]:>6.3f}; {rx[1]:>6.3f}) | {rfx:<11.5f} | ({rg[0]:>6.3f}; {rg[1]:>6.3f}) | "
                f"{rgn:<9.4f} | ({rd[0]:>6.3f}; {rd[1]:>6.3f}) | {rh:<9.4e} | {rspl:<6} | {rfb:<11.5f}"
            )
        print("-" * 136)
        print(
            f"=> x* = ({x[0]:.6f}; {x[1]:.6f}), F(x*) = {fx:.6f}, ||x* - x_точн||_2 = {err_exact:.6f}, "
            f"n = {n_iter}, NF = {nf}, N_gradF = {ng}\n"
        )

    return {
        "metric": metric,
        "h0": h0,
        "x_star": x,
        "f_star": fx,
        "n": n_iter,
        "nf": nf,
        "ng": ng,
        "err": err_exact,
        "traj": np.array(trajectory),
    }


def plot_trajectories(x0, x_exact, results_by_metric, h0, filename):
    traj_s = results_by_metric["sphere"]["traj"]
    traj_c = results_by_metric["cube"]["traj"]
    traj_o = results_by_metric["octa"]["traj"]

    all_pts = np.vstack([traj_s, traj_c, traj_o, x_exact.reshape(1, 2)])
    x1_min = min(float(np.min(all_pts[:, 0])), x_exact[0]) - 0.8
    x1_max = max(float(np.max(all_pts[:, 0])), x_exact[0]) + 0.8
    x2_min = min(float(np.min(all_pts[:, 1])), x_exact[1]) - 0.8
    x2_max = max(float(np.max(all_pts[:, 1])), x_exact[1]) + 0.8

    x1_grid = np.linspace(x1_min, x1_max, 300)
    x2_grid = np.linspace(x2_min, x2_max, 300)
    X1, X2 = np.meshgrid(x1_grid, x2_grid)
    Z = 2.0 * X1**2 + 3.0 * X2**2 + 2.0 * X1 * X2 - 4.0 * X1 + 3.0 * X2

    f_min_val = F(x_exact)
    f_start_val = F(x0)
    levels = np.geomspace(max(0.05, 0.01 * abs(f_start_val - f_min_val)), max(1.0, f_start_val - f_min_val), 10) + f_min_val

    plt.figure(figsize=(9, 6))
    cs = plt.contour(X1, X2, Z, levels=sorted(levels), colors="slategray", alpha=0.65, linewidths=1.1)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.1f")

    plt.plot(traj_s[:, 0], traj_s[:, 1], "-o", markersize=4, linewidth=1.8, color="tab:blue",
             label=f"Сферична (n={results_by_metric['sphere']['n']})")
    plt.plot(traj_c[:, 0], traj_c[:, 1], "-s", markersize=4, linewidth=1.8, color="tab:orange",
             label=f"Кубічна (n={results_by_metric['cube']['n']})")
    plt.plot(traj_o[:, 0], traj_o[:, 1], "-^", markersize=4.5, linewidth=1.8, color="tab:green",
             label=f"Октаедрична (n={results_by_metric['octa']['n']})")

    plt.scatter([x0[0]], [x0[1]], color="black", s=65, zorder=5, label=f"Старт $x^0=({x0[0]:.0f}; {x0[1]:.0f})$")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=80, zorder=6,
                label=f"Точний мінімум $x^*=({x_exact[0]:.1f}; {x_exact[1]:.1f})$")

    plt.title(f"Лінії рівня $F(x_1, x_2)$ та траєкторії трьох метрик ($h_0 = {h0}$, Варіант 2)")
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
    h0_values = [1.0, 0.7]

    check_partial_derivatives([(5.0, -6.0), (1.5, -1.0), (0.0, 0.0), (-1.0, 2.0)])
    check_descent_directions(x0)

    summary_rows = []
    for h0 in h0_values:
        res_map = {}
        for m_key in ["sphere", "cube", "octa"]:
            res = gradient_metric_method(x0, h0=h0, eps=eps, metric=m_key, x_exact=x_exact, verbose=True)
            res_map[m_key] = res
            summary_rows.append(res)

        img_path = plot_trajectories(x0, x_exact, res_map, h0=h0, filename=f"trajectories_h{h0}.png")
        print(f"Графік для h0 = {h0} збережено у {img_path}\n")

    print("=" * 102)
    print("ЗВЕДЕНА ТАБЛИЦЯ: ПОРІВНЯННЯ ТРЬОХ МЕТРИК ДЛЯ h0 = 1.0 ТА h0 = 0.7 (ВАРІАНТ 2)")
    print("=" * 102)
    print(
        f"{'Метрика':<16} | {'h0':<5} | {'n':<4} | {'NF':<5} | {'N_gradF':<7} | {'Разом':<6} | "
        f"{'||x* - x_точн||_2':<16} | {'x* (x1; x2)'}"
    )
    print("-" * 102)
    name_short = {"sphere": "Сферична (L2)", "cube": "Кубічна (L_inf)", "octa": "Октаедрична (L1)"}
    for r in summary_rows:
        total_calls = r["nf"] + r["ng"]
        xs = r["x_star"]
        print(
            f"{name_short[r['metric']]:<16} | {r['h0']:<5.1f} | {r['n']:<4} | {r['nf']:<5} | {r['ng']:<7} | "
            f"{total_calls:<6} | {r['err']:<16.6f} | ({xs[0]:.5f}; {xs[1]:.5f})"
        )
    print("=" * 102)
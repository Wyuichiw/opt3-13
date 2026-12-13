from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def F_var2(x):
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * x1**2 + 3.0 * x2**2 + 2.0 * x1 * x2 - 4.0 * x1 + 3.0 * x2


def G_nonsmooth(x):
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * abs(x1 - 1.0) + 3.0 * abs(x2 + 2.0) + 0.5 * (x1 - 1.0) ** 2


def F_rosen(x):
    x1, x2 = float(x[0]), float(x[1])
    return (1.0 - x1) ** 2 + 100.0 * (x2 - x1**2) ** 2


def explore(eval_f, y, Fy, d):
    z = y.copy()
    Fz = Fy
    probes = 0
    for i in range(len(z)):
        t = z.copy()
        t[i] += d
        Ft = eval_f(t)
        probes += 1
        if Ft < Fz:
            z, Fz = t, Ft
            continue

        t = z.copy()
        t[i] -= d
        Ft = eval_f(t)
        probes += 1
        if Ft < Fz:
            z, Fz = t, Ft
    return z, Fz, probes

def hooke_jeeves(F_func, x0, d0=1.0, eps=0.01, max_steps=10000):
    nf = 0

    def eval_f(pt):
        nonlocal nf
        nf += 1
        return F_func(pt)

    base = np.array(x0, dtype=float)
    Fb = eval_f(base)

    y = base.copy()
    Fy = Fb
    d = float(d0)
    from_pattern = False

    bases = [base.copy()]
    protocol = []
    k = 0  

    for _ in range(max_steps):
        src_name = "зразка" if from_pattern else "бази"
        y_start = y.copy()
        Fy_start = Fy

        z, Fz, probes = explore(eval_f, y, Fy, d)
        protocol.append({
            "k": k,
            "action": f"дослідний із {src_name}",
            "from": y_start,
            "F_from": Fy_start,
            "d": d,
            "to": z.copy(),
            "F_to": Fz,
            "probes": probes,
            "nf": nf,
        })

        if Fz < Fb:
            
            k += 1
            y_new = z + (z - base)
            Fy_new = eval_f(y_new)
            base, Fb = z.copy(), Fz
            bases.append(base.copy())
            y, Fy, from_pattern = y_new, Fy_new, True

            protocol.append({
                "k": k,
                "action": "нова база -> зразок",
                "from": base.copy(),
                "F_from": Fb,
                "d": d,
                "to": y.copy(),
                "F_to": Fy,
                "probes": 1,
                "nf": nf,
            })
        elif from_pattern:
            
            y, Fy, from_pattern = base.copy(), Fb, False
            protocol.append({
                "k": k,
                "action": "повернення в базу",
                "from": base.copy(),
                "F_from": Fb,
                "d": d,
                "to": base.copy(),
                "F_to": Fb,
                "probes": 0,
                "nf": nf,
            })
        else:
            
            d /= 2.0
            stop_flag = d < eps
            protocol.append({
                "k": k,
                "action": "дроблення d -> СТОП" if stop_flag else "дроблення d",
                "from": base.copy(),
                "F_from": Fb,
                "d": d,
                "to": base.copy(),
                "F_to": Fb,
                "probes": 0,
                "nf": nf,
            })
            if stop_flag:
                break

    return {
        "x_star": base,
        "f_star": Fb,
        "n_bases": len(bases) - 1,  
        "nf": nf,
        "bases": np.array(bases),
        "protocol": protocol,
    }


def print_protocol(res, title):
    print(title)
    print(
        f"{'k':<3} | {'Дія':<22} | {'Звідки (x1; x2)':<18} | {'F_зв':<10} | "
        f"{'d':<8} | {'Куди (x1; x2)':<18} | {'F_куди':<10} | {'Проб':<4} | {'NF'}"
    )
    print("-" * 120)
    for row in res["protocol"]:
        p_from = row["from"]
        p_to = row["to"]
        print(
            f"{row['k']:<3} | {row['action']:<22} | ({p_from[0]:>7.3f}; {p_from[1]:>7.3f}) | "
            f"{row['F_from']:<10.4f} | {row['d']:<8.4f} | ({p_to[0]:>7.3f}; {p_to[1]:>7.3f}) | "
            f"{row['F_to']:<10.4f} | {row['probes']:<4} | {row['nf']}"
        )
    print("-" * 120)


def plot_hooke_jeeves(x0, x_exact, res_d1, res_d07, filename="hooke_jeeves_plot.png"):
    all_pts = np.vstack([res_d1["bases"], res_d07["bases"], x_exact.reshape(1, 2)])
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
        res_d1["bases"][:, 0], res_d1["bases"][:, 1], "--o", markersize=5.5, linewidth=2.0,
        color="tab:brown", label=f"Хук–Дживс, $\\Delta_0 = 1.0$: {res_d1['n_bases']} баз, $N_F={res_d1['nf']}$"
    )
    plt.plot(
        res_d07["bases"][:, 0], res_d07["bases"][:, 1], "-^", markersize=5.0, linewidth=1.8,
        color="teal", label=f"Хук–Дживс, $\\Delta_0 = 0.7$: {res_d07['n_bases']} баз, $N_F={res_d07['nf']}$"
    )

    plt.scatter([x0[0]], [x0[1]], color="black", s=70, zorder=6, label=f"Старт $x_{{(0)}}=({x0[0]:.0f}; {x0[1]:.0f})$")
    plt.scatter([x_exact[0]], [x_exact[1]], color="crimson", s=85, zorder=7,
                label=f"Точний мінімум $x^*=({x_exact[0]:.1f}; {x_exact[1]:.1f})$")

    plt.title("Метод Хука–Дживса: лінії рівня $F(x_1, x_2)$ та траєкторії базових точок (Варіант 2)")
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


    res_d1 = hooke_jeeves(F_var2, x0, d0=1.0, eps=0.01)
    print_protocol(res_d1, "1. ПРОТОКОЛ ПРОГОНУ: ВАРІАНТ 2, Delta_0 = 1.0, eps = 0.01")
    err_d1 = float(np.linalg.norm(res_d1["x_star"] - x_exact))
    print(
        f"=> x* = ({res_d1['x_star'][0]:.6f}; {res_d1['x_star'][1]:.6f}), F(x*) = {res_d1['f_star']:.6f}, "
        f"||x* - x_точн|| = {err_d1:.6f}, баз = {res_d1['n_bases']}, NF = {res_d1['nf']}\n"
    )

    res_d07 = hooke_jeeves(F_var2, x0, d0=0.7, eps=0.01)
    err_d07 = float(np.linalg.norm(res_d07["x_star"] - x_exact))
    print("2. ДРУГИЙ ПРОГІН: ВАРІАНТ 2, Delta_0 = 0.7, eps = 0.01 (БАЗОВІ ТОЧКИ)")
    print(f"{'k':<4} | {'x_(k) (x1; x2)':<20} | {'F(x_(k))'}")
    print("-" * 42)
    for idx, bpt in enumerate(res_d07["bases"]):
        print(f"{idx:<4} | ({bpt[0]:>8.4f}; {bpt[1]:>8.4f}) | {F_var2(bpt):.5f}")
    print("-" * 42)
    print(
        f"=> x* = ({res_d07['x_star'][0]:.6f}; {res_d07['x_star'][1]:.6f}), F(x*) = {res_d07['f_star']:.6f}, "
        f"||x* - x_точн|| = {err_d07:.6f}, баз = {res_d07['n_bases']}, NF = {res_d07['nf']}\n"
    )

    x0_G = np.array([5.0, -3.0], dtype=float)
    x_exact_G = np.array([1.0, -2.0], dtype=float)
    res_G = hooke_jeeves(G_nonsmooth, x0_G, d0=1.0, eps=0.01)
    err_G = float(np.linalg.norm(res_G["x_star"] - x_exact_G))
    print("3. НЕГЛАДКА ФУНКЦІЯ G(x1, x2) = 2|x1-1| + 3|x2+2| + 0.5(x1-1)^2, старт (5; -3)")
    print(
        f"=> x* = ({res_G['x_star'][0]:.6f}; {res_G['x_star'][1]:.6f}), G(x*) = {res_G['f_star']:.6f}, "
        f"||x* - (1; -2)|| = {err_G:.6f}, баз = {res_G['n_bases']}, NF = {res_G['nf']}\n"
    )

    x0_ros = np.array([-1.2, 1.0], dtype=float)
    x_exact_ros = np.array([1.0, 1.0], dtype=float)
    res_ros_001 = hooke_jeeves(F_rosen, x0_ros, d0=1.0, eps=0.01)
    res_ros_1e4 = hooke_jeeves(F_rosen, x0_ros, d0=1.0, eps=1e-4)

    print("4. ФУНКЦІЯ РОЗЕНБРОКА, СТАРТ (-1.2; 1), Delta_0 = 1.0 (ПАСТКА КРИТЕРІЮ ЗУПИНКИ)")
    print(f"{'eps':<8} | {'Баз':<5} | {'NF':<6} | {'x* (x1; x2)':<20} | {'f(x*)':<11} | {'||x* - (1; 1)||'}")
    print("-" * 76)
    for eps_val, r in [(0.01, res_ros_001), (1e-4, res_ros_1e4)]:
        err_r = float(np.linalg.norm(r["x_star"] - x_exact_ros))
        print(
            f"{eps_val:<8g} | {r['n_bases']:<5} | {r['nf']:<6} | "
            f"({r['x_star'][0]:>8.4f}; {r['x_star'][1]:>8.4f}) | {r['f_star']:<11.2e} | {err_r:.6f}"
        )
    print("-" * 76 + "\n")

    print("=" * 96)
    print("5. ЗВЕДЕНА ТАБЛИЦЯ: ХУК–ДЖИВС ПРОТИ МЕТОДІВ ЛР 8–9 (ВАРІАНТ 2 ТА РОЗЕНБРОК)")
    print("=" * 96)
    print(f"{'Задача / Метод':<42} | {'Потрібно':<10} | {'Ітер./Баз':<10} | {'Звернень (NF+Ng)':<16} | {'Похибка'}")
    print("-" * 96)
    print(f"{'Варіант 2: Сферична (ЛР 8, h0=1)':<42} | {'grad F':<10} | {'12':<10} | {'34 (21F + 13g)':<16} | {'1.42e-03'}")
    print(f"{'Варіант 2: Кубічна (ЛР 8, h0=1)':<42} | {'sign grad':<10} | {'7':<10} | {'18 (10F + 8g)':<16} | {'0.00e+00'}")
    print(f"{'Варіант 2: Октаедрична (ЛР 8, h0=1)':<42} | {'max |g|':<10} | {'9':<10} | {'21 (11F + 10g)':<16} | {'0.00e+00'}")
    print(f"{'Варіант 2: Флетчер–Рівс (ЛР 9)':<42} | {'grad F':<10} | {'2':<10} | {'74 (71F + 3g)':<16} | {'1.17e-06'}")
    for label, res, err in [
        ("Варіант 2: Хук–Дживс (d0=1.0, eps=0.01)", res_d1, err_d1),
        ("Варіант 2: Хук–Дживс (d0=0.7, eps=0.01)", res_d07, err_d07),
    ]:
        bases_str = f"{res['n_bases']} баз"
        nf_str = f"{res['nf']} F"
        print(f"{label:<42} | {'лише F':<10} | {bases_str:<10} | {nf_str:<16} | {err:.2e}")

    print("-" * 96)
    print(f"{'Розенброк: Сферична (ЛР 8)':<42} | {'grad F':<10} | {'3797':<10} | {'7607':<16} | {'2.2e-02'}")
    print(f"{'Розенброк: Флетчер–Рівс (ЛР 9, n=2)':<42} | {'grad F':<10} | {'31':<10} | {'956':<16} | {'2.9e-03'}")

    for label, res in [
        ("Розенброк: Хук–Дживс (eps=0.01)", res_ros_001),
        ("Розенброк: Хук–Дживс (eps=1e-4)", res_ros_1e4),
    ]:
        bases_str = f"{res['n_bases']} баз"
        nf_str = f"{res['nf']} F"
        err_r = np.linalg.norm(res["x_star"] - x_exact_ros)
        print(f"{label:<42} | {'лише F':<10} | {bases_str:<10} | {nf_str:<16} | {err_r:.2e}")
    print("=" * 96)

    saved_path = plot_hooke_jeeves(x0, x_exact, res_d1, res_d07)
    print(f"Графік збережено у {saved_path}")
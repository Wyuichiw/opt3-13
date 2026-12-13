import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return (2 * x + 1) * (3 * x + 2) * math.cbrt(3 * x + 2)


def powell_method(x1_init, dx, sf, sx, x_exact, max_iter=50):
    nf = 0
    rows = []

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

  
    x1 = x1_init
    x2 = x1 + dx
    f1 = eval_f(x1)
    f2 = eval_f(x2)
    x3 = x1 + 2 * dx if f1 > f2 else x1 - dx
    f3 = eval_f(x3)

    start_pts = [(x1, f1), (x2, f2), (x3, f3)]
    first_parabola = None
    x_star = None
    f_star = None
    n_iter = 0

    print("МЕТОД ПАУЕЛЛА (ТАБЛИЦЯ 4.7)")
    print(f"Вхідні дані: x1 = {x1}, dx = {dx}, sigma_f = {sf}, sigma_x = {sx}")
    print(
        f"{'k':<3} | {'x1':<9} | {'x2':<9} | {'x3':<9} | "
        f"{'f(x1)':<10} | {'f(x2)':<10} | {'f(x3)':<10} | "
        f"{'a1':<10} | {'a2':<10} | {'x~':<9} | {'f(x~)':<10} | "
        f"{'|df|':<8} | {'|dx|':<8} | {'Дія'}"
    )
    print("-" * 165)

    for k in range(1, max_iter + 1):
        xs = [x1, x2, x3]
        fs = [f1, f2, f3]

        # Захист від збігу точок (ділення на нуль)
        if abs(x2 - x1) <= 1e-12 or abs(x3 - x1) <= 1e-12 or abs(x3 - x2) <= 1e-12:
            print(f"Зупинка на кроці {k}: точки збіглися (|xi - xj| <= 1e-12).")
            i_best = fs.index(min(fs))
            x_star, f_star = xs[i_best], fs[i_best]
            break

        i_min = fs.index(min(fs))
        i_max = fs.index(max(fs))
        x_min, f_min = xs[i_min], fs[i_min]
        x_max = xs[i_max]

        a1 = (f2 - f1) / (x2 - x1)
        a2 = ((f3 - f1) / (x3 - x1) - a1) / (x3 - x2)

        if k == 1:
            first_parabola = (f1, a1, a2, x1, x2)

        if abs(a2) <= 1e-14:
            print(f"Зупинка на кроці {k}: a2 = 0 (точки на одній прямій), змініть dx.")
            x_star, f_star = x_min, f_min
            break

        if a2 > 0:
            xt = -a1 / (2 * a2) + (x1 + x2) / 2
            note = ""
        else:
            xt = 2 * x_min - x_max
            note = " (a2<=0: відбиття)"

        ft = eval_f(xt)
        n_iter = k

        df_check = abs(f_min - ft)
        dx_check = abs(x_min - xt)

      
        if df_check <= sf and dx_check <= sx:
            action = f"обидві <= sigma -> СТОП{note}"
            rows.append((k, x1, x2, x3, f1, f2, f3, a1, a2, xt, ft, df_check, dx_check, action))
            x_star, f_star = xt, ft
            break

        
        if any(abs(xt - existing_x) <= 1e-12 for existing_x in xs):
            action = f"x~ збіглася з наявною точкою -> СТОП{note}"
            rows.append((k, x1, x2, x3, f1, f2, f3, a1, a2, xt, ft, df_check, dx_check, action))
            x_star, f_star = (xt, ft) if ft <= f_min else (x_min, f_min)
            break

      
        action = f"x_{i_max + 1} <- x~{note}"
        rows.append((k, x1, x2, x3, f1, f2, f3, a1, a2, xt, ft, df_check, dx_check, action))
        xs[i_max], fs[i_max] = xt, ft
        x1, x2, x3 = xs
        f1, f2, f3 = fs

    for r in rows:
        rk, rx1, rx2, rx3, rf1, rf2, rf3, ra1, ra2, rxt, rft, rdf, rdx, ract = r
        print(
            f"{rk:<3} | {rx1:<9.6f} | {rx2:<9.6f} | {rx3:<9.6f} | "
            f"{rf1:<10.6f} | {rf2:<10.6f} | {rf3:<10.6f} | "
            f"{ra1:<10.5f} | {ra2:<10.5f} | {rxt:<9.6f} | {rft:<10.6f} | "
            f"{rdf:<8.5f} | {rdx:<8.5f} | {ract}"
        )

    err = abs(x_star - x_exact)
    print("-" * 165)
    print(
        f"=> x* = {x_star:.6f}, f(x*) = {f_star:.6f}, похибка |x* - x*_точн| = {err:.6f}, "
        f"ітерацій n = {n_iter}, Nf = {nf} (перевірка Nf - n = {nf - n_iter})\n"
    )
    return x_star, f_star, n_iter, nf, err, start_pts, first_parabola



def dichotomy_ref(a, b, sigma, eps, x_exact):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    k = 0
    while (b - a) > sigma:
        k += 1
        x1 = (a + b) / 2 - eps / 2
        x2 = x1 + eps
        if eval_f(x1) < eval_f(x2):
            b = x2
        else:
            a = x1
    x_star = (a + b) / 2
    return x_star, k, nf, abs(x_star - x_exact)


def half_division_ref(a, b, sigma, x_exact):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    k = 0
    L = b - a
    xm = (a + b) / 2
    fm = eval_f(xm)
    while L > sigma:
        k += 1
        x1 = a + L / 4
        x2 = b - L / 4
        f1 = eval_f(x1)
        f2 = eval_f(x2)
        if f1 < fm:
            b, xm, fm = xm, x1, f1
        elif f2 < fm:
            a, xm, fm = xm, x2, f2
        else:
            a, b = x1, x2
        L = b - a
    x_star = (a + b) / 2
    return x_star, k, nf, abs(x_star - x_exact)


def golden_section_ref(a, b, eps, x_exact):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    tau = (math.sqrt(5) - 1) / 2
    x1 = a + (1 - tau) * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = eval_f(x1), eval_f(x2)
    k = 0
    while (b - a) > eps:
        k += 1
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = a + (1 - tau) * (b - a)
            f1 = eval_f(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = eval_f(x2)
    x_star = (a + b) / 2
    return x_star, k, nf, abs(x_star - x_exact)


def fibonacci_ref(a, b, eps, x_exact):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    L0 = b - a
    F = [0, 1, 1]
    while F[-1] < L0 / eps:
        F.append(F[-1] + F[-2])
    N = len(F) - 1
    delta = eps / 10.0

    m = N
    x1 = a + (F[m - 2] / F[m]) * (b - a)
    x2 = a + (F[m - 1] / F[m]) * (b - a)
    f1, f2 = eval_f(x1), eval_f(x2)

    for step in range(N - 2):
        m = N - step
        if f1 <= f2:
            b = x2
            if step < N - 3:
                next_m = m - 1
                if next_m > 3:
                    x2, f2 = x1, f1
                    x1 = a + (F[next_m - 2] / F[next_m]) * (b - a)
                    f1 = eval_f(x1)
                else:
                    x2 = x1 + delta
                    f2 = eval_f(x2)
        else:
            a = x1
            if step < N - 3:
                next_m = m - 1
                if next_m > 3:
                    x1, f1 = x2, f2
                    x2 = a + (F[next_m - 1] / F[next_m]) * (b - a)
                    f2 = eval_f(x2)
                else:
                    x1, f1 = x2, f2
                    x2 = x1 + delta
                    f2 = eval_f(x2)
    x_star = (a + b) / 2
    return x_star, N - 2, nf, abs(x_star - x_exact)


def plot_results(a0, b0, x_star, f_star, start_pts, parabola_params, filename="powell_plot.png"):
    xs = np.linspace(a0 - 0.03, b0 + 0.03, 500)
    ys = [f(val) for val in xs]

    plt.figure(figsize=(9, 5.5))
    plt.plot(xs, ys, label=r"$f(x) = (2x+1)(3x+2)\sqrt[3]{3x+2}$", linewidth=2)

    if parabola_params is not None:
        a0_p, a1_p, a2_p, px1, px2 = parabola_params
        y_parab = [a0_p + a1_p * (val - px1) + a2_p * (val - px1) * (val - px2) for val in xs]
        plt.plot(xs, y_parab, "--", color="tab:orange", linewidth=1.8, label="Парабола 1-ї ітерації $y(x)$")

    plt.scatter(
        [p[0] for p in start_pts],
        [p[1] for p in start_pts],
        color="tab:blue",
        s=55,
        zorder=4,
        label="Стартові точки $x_1, x_2, x_3$",
    )
    plt.scatter([x_star], [f_star], color="crimson", s=75, zorder=5, label=f"Мінімум Пауелла $x^* \\approx {x_star:.6f}$")

    plt.title("Метод Пауелла: цільова функція, стартові точки та парабола 1-ї ітерації (Варіант 2)")
    plt.xlabel("$x$")
    plt.ylabel("$f(x)$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    a0, b0 = -0.65, -0.45
    x1_init = a0        # ліва межа інтервалу Свенна
    dx = 0.05           # частка довжини інтервалу L0 = 0.2
    sf = 0.01
    sx = 0.001
    x_exact = -4.0 / 7.0  # точний мінімум -0.57142857

    x_pow, f_pow, n_pow, nf_pow, err_pow, start_pts, parabola_1 = powell_method(
        x1_init, dx, sf, sx, x_exact
    )

    # Порівняння у зведеній табл. 4.1 (однакова точність інтервалу/похибки)
    x_di, n_di, nf_di, err_di = dichotomy_ref(a0, b0, sigma=0.01, eps=0.001, x_exact=x_exact)
    x_hd, n_hd, nf_hd, err_hd = half_division_ref(a0, b0, sigma=0.01, x_exact=x_exact)
    x_gs, n_gs, nf_gs, err_gs = golden_section_ref(a0, b0, eps=0.01, x_exact=x_exact)
    x_fb, n_fb, nf_fb, err_fb = fibonacci_ref(a0, b0, eps=0.01, x_exact=x_exact)

    
    _, _, nf_gs_eq, _ = golden_section_ref(a0, b0, eps=max(2 * err_pow, 1e-5), x_exact=x_exact)
    _, _, nf_fb_eq, _ = fibonacci_ref(a0, b0, eps=max(2 * err_pow, 1e-5), x_exact=x_exact)

    print("=" * 94)
    print("ЗВЕДЕНА ТАБЛИЦЯ 4.1: ПОРІВНЯННЯ МЕТОДІВ ЛР 2–5 (ВАРІАНТ 2)")
    print("=" * 94)
    print(f"{'Метод':<28} | {'x*':<11} | {'|x* - x_точн|':<14} | {'Ітерацій n':<10} | {'Nf':<6}")
    print("-" * 94)
    print(f"{'Дихотомія (sigma=0.01)':<28} | {x_di:<11.6f} | {err_di:<14.6f} | {n_di:<10} | {nf_di:<6}")
    print(f"{'Половинний поділ (0.01)':<28} | {x_hd:<11.6f} | {err_hd:<14.6f} | {n_hd:<10} | {nf_hd:<6}")
    print(f"{'Золотий переріз (eps=0.01)':<28} | {x_gs:<11.6f} | {err_gs:<14.6f} | {n_gs:<10} | {nf_gs:<6}")
    print(f"{'Чисел Фібоначчі (eps=0.01)':<28} | {x_fb:<11.6f} | {err_fb:<14.6f} | {n_fb:<10} | {nf_fb:<6}")
    print(f"{'Пауелл (sf=0.01, sx=0.001)':<28} | {x_pow:<11.6f} | {err_pow:<14.6f} | {n_pow:<10} | {nf_pow:<6}")
    print("=" * 94)
    print(
        f"При однаковій похибці (~{err_pow:.6f}): Пауелл витрачає Nf = {nf_pow}, "
        f"тоді як Фібоначчі потребує Nf = {nf_fb_eq}, а Золотий переріз — Nf = {nf_gs_eq}."
    )

    saved_path = plot_results(a0, b0, x_pow, f_pow, start_pts, parabola_1)
    print(f"Графік збережено у {saved_path}")
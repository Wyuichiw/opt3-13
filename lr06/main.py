import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return (2 * x + 1) * (3 * x + 2) * math.cbrt(3 * x + 2)


def df(x):
    return (14 * x + 8) * math.cbrt(3 * x + 2)


def d2f(x):
    val = 3 * x + 2
    if abs(val) < 1e-14:
        return float("inf")
    return (56 * x + 36) / (math.cbrt(val) ** 2)


def check_derivatives(test_points, h=1e-5):
    print("1. ЧИСЕЛЬНА ПЕРЕВІРКА ПОХІДНИХ (h = 1e-5)")
    print(f"{'x':<8} | {'df аналіт.':<13} | {'df чисел.':<13} | {'|err df|':<11} | {'d2f аналіт.':<13} | {'d2f чисел.':<13} | {'|err d2f|'}")
    print("-" * 98)
    for x in test_points:
        df_num = (f(x + h) - f(x - h)) / (2 * h)
        d2f_num = (df(x + h) - df(x - h)) / (2 * h)
        df_an = df(x)
        d2f_an = d2f(x)
        print(
            f"{x:<8.3f} | {df_an:<13.6f} | {df_num:<13.6f} | {abs(df_an - df_num):<11.2e} | "
            f"{d2f_an:<13.6f} | {d2f_num:<13.6f} | {abs(d2f_an - d2f_num):<11.2e}"
        )
    print()


def classic_newton(x0, eps, max_iter=50, verbose=True):
    nf, ndf, nd2f = 0, 0, 0
    rows = []
    tangents = []

    def eval_df(val):
        nonlocal ndf
        ndf += 1
        return df(val)

    def eval_d2f(val):
        nonlocal nd2f
        nd2f += 1
        return d2f(val)

    x = x0
    status = "ok"
    n_iter = 0

    for k in range(max_iter):
        d1 = eval_df(x)
        fx_disp = f(x)  

        if abs(d1) <= eps:
            rows.append((k, x, fx_disp, d1, abs(d1), None, "СТОП: |f'| <= eps"))
            n_iter = k
            break

        d2 = eval_d2f(x)
        if not math.isfinite(d2) or d2 <= 1e-12:
            rows.append((k, x, fx_disp, d1, abs(d1), d2, "ЗУПИНКА: f'' <= 0 (напрямок не вниз)"))
            status = "non_convex"
            n_iter = k
            break

        rows.append((k, x, fx_disp, d1, abs(d1), d2, "крок (3.4)"))
        if len(tangents) < 2:
            tangents.append((x, d1, d2))

        x_next = x - d1 / d2
        if abs(x_next) > 1e6:
            status = "diverged"
            x = x_next
            n_iter = k + 1
            break

        x = x_next
        n_iter = k + 1
    else:
        status = "max_iter"

    if verbose:
        print(f"ЧАСТИНА А. КЛАСИЧНИЙ МЕТОД НЬЮТОНА (старт x0 = {x0}, eps = {eps})")
        print(f"{'k':<3} | {'x_k':<11} | {'f(x_k)':<11} | {'f\'(x_k)':<11} | {'|f\'(x_k)|':<11} | {'f\'\'(x_k)':<11} | {'Примітка'}")
        print("-" * 92)
        for rk, rx, rfx, rd1, rad1, rd2, rnote in rows:
            d2_str = f"{rd2:<11.5f}" if rd2 is not None else f"{'-':<11}"
            print(f"{rk:<3} | {rx:<11.6f} | {rfx:<11.6f} | {rd1:<11.6f} | {rad1:<11.6f} | {d2_str} | {rnote}")
        print("-" * 92)
        print(f"Статус: {status}, x* = {x:.6f}, ітерацій n = {n_iter}, звернень: {nf} f + {ndf} f' + {nd2f} f''\n")

    return x, n_iter, (nf, ndf, nd2f), status, tangents


def newton_raphson(x0, eps, alpha=0.5, t_min=1e-8, max_iter=50, verbose=True):
    nf, ndf, nd2f = 0, 0, 0
    rows = []

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    def eval_df(val):
        nonlocal ndf
        ndf += 1
        return df(val)

    def eval_d2f(val):
        nonlocal nd2f
        nd2f += 1
        return d2f(val)

    x = x0
    fx = eval_f(x)
    d1 = eval_df(x)
    d2 = eval_d2f(x)

    status = "ok"
    n_iter = 0

    for k in range(max_iter):
        if abs(d1) <= eps:
            rows.append((k, x, fx, d1, d2, None, None, None, None, "СТОП: |f'(x_k)| <= eps"))
            n_iter = k
            break

        if not math.isfinite(d2) or d2 <= 1e-12:
            rows.append((k, x, fx, d1, d2, None, None, None, None, "ЗУПИНКА: f''(x_k) <= 0"))
            status = "non_convex"
            n_iter = k
            break

        t = 1.0
        while True:
            xb = x - t * d1 / d2
            d1b = eval_df(xb)

            
            if abs(d1b) <= eps:
                rows.append((k + 1, x, fx, d1, d2, t, xb, None, d1b, "СТОП: |f'(x~)| <= eps"))
                x, d1 = xb, d1b
                n_iter = k + 1
                status = "ok"
                break

            #
            fb = eval_f(xb)
            rhs = -alpha * t * (d1 ** 2) / d2
            cond_ok = (fb - fx) <= rhs

            if cond_ok:
                rows.append((k + 1, x, fx, d1, d2, t, xb, fb, d1b, "умова (3.10) ТАК -> прийнято"))
                x, fx, d1 = xb, fb, d1b
                d2 = eval_d2f(x) 
                n_iter = k + 1
                break
            else:
                rows.append((k + 1, x, fx, d1, d2, t, xb, fb, d1b, "умова (3.10) НІ -> t = t/2"))
                t /= 2.0
                if t < t_min:
                    rows.append((k + 1, x, fx, d1, d2, t, xb, fb, d1b, "крок 9: t < t_min -> СТОП у x_k"))
                    status = "t_min_stop"
                    n_iter = k + 1
                    break

        if status != "ok" or abs(d1) <= eps:
            break
    else:
        status = "max_iter"

    if verbose:
        print(f"ЧАСТИНА Б. НЬЮТОН-РАФСОН ІЗ РЕГУЛЮВАННЯМ КРОКУ (старт x0 = {x0}, eps = {eps}, alpha = {alpha})")
        print(
            f"{'k':<3} | {'x_k':<10} | {'f(x_k)':<10} | {'f\'(x_k)':<10} | {'f\'\'(x_k)':<10} | "
            f"{'t':<7} | {'x~':<10} | {'f(x~)':<10} | {'f\'(x~)':<10} | {'Рішення'}"
        )
        print("-" * 124)
        for rk, rx, rfx, rd1, rd2, rt, rxb, rfb, rd1b, rnote in rows:
            t_s = f"{rt:<7.4f}" if rt is not None else f"{'-':<7}"
            xb_s = f"{rxb:<10.6f}" if rxb is not None else f"{'-':<10}"
            fb_s = f"{rfb:<10.6f}" if rfb is not None else f"{'-':<10}"
            d1b_s = f"{rd1b:<10.6f}" if rd1b is not None else f"{'-':<10}"
            d2_s = f"{rd2:<10.4f}" if rd2 is not None else f"{'-':<10}"
            print(
                f"{rk:<3} | {rx:<10.6f} | {rfx:<10.6f} | {rd1:<10.6f} | {d2_s} | "
                f"{t_s} | {xb_s} | {fb_s} | {d1b_s} | {rnote}"
            )
        print("-" * 124)
        print(f"Статус: {status}, x* = {x:.6f}, ітерацій n = {n_iter}, звернень: {nf} f + {ndf} f' + {nd2f} f''\n")

    return x, n_iter, (nf, ndf, nd2f), status


def plot_phi_and_tangents(a0, b0, x_star, tangents, filename="newton_tangents.png"):
    xs = np.linspace(a0 - 0.01, b0 + 0.03, 500)
    phis = [df(val) for val in xs]

    plt.figure(figsize=(9, 5.5))
    plt.axhline(0, color="black", linewidth=1)
    plt.plot(xs, phis, label=r"$\varphi(x) = f'(x) = (14x+8)\sqrt[3]{3x+2}$", linewidth=2.2)

    colors = ["tab:orange", "tab:green"]
    for idx, (xk, d1k, d2k) in enumerate(tangents):
       
        x_next = xk - d1k / d2k
        x_line = np.linspace(min(xk, x_next) - 0.03, max(xk, x_next) + 0.03, 100)
        y_line = [d1k + d2k * (val - xk) for val in x_line]
        plt.plot(x_line, y_line, "--", color=colors[idx], linewidth=1.8, label=f"Дотична в $x_{idx} = {xk:.4f}$")
        plt.scatter([xk], [d1k], color=colors[idx], s=55, zorder=4)
        plt.scatter([x_next], [0], color=colors[idx], marker="x", s=65, zorder=5)

    plt.scatter([x_star], [0], color="crimson", s=75, zorder=6, label=f"Корінь $x^* \\approx {x_star:.6f}$")
    plt.title(r"Метод Ньютона: $\varphi(x) = f'(x)$ та дотичні 1-ї і 2-ї ітерацій (Варіант 2)")
    plt.xlabel("$x$")
    plt.ylabel(r"$\varphi(x) = f'(x)$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    a0, b0 = -0.65, -0.45
    eps = 0.001
    alpha = 0.5
    x_exact = -4.0 / 7.0  # -0.57142857

    check_derivatives([-0.65, -0.60, -0.55, -0.45])

    
    classic_newton(a0, eps)
    newton_raphson(a0, eps, alpha=alpha)

    
    x_nw, n_nw, cnt_nw, st_nw, tangents_nw = classic_newton(b0, eps)
    x_nr, n_nr, cnt_nr, st_nr = newton_raphson(b0, eps, alpha=alpha)

   
    print("=" * 102)
    print("ЕКСПЕРИМЕНТ ЗІ СТАРТАМИ (a0 = -0.65, b0 = -0.45, далекий старт x0 = 2.0)")
    print("=" * 102)
    print(f"{'Старт x0':<12} | {'Метод':<24} | {'Статус':<12} | {'x*':<11} | {'|x* - x_точн|':<14} | {'Ітер.':<6} | {'Звернення'}")
    print("-" * 102)
    for start_val in [a0, b0, 2.0]:
        xn, nn, cn, sn, _ = classic_newton(start_val, eps, verbose=False)
        xnr, nnr, cnr, snr = newton_raphson(start_val, eps, alpha=alpha, verbose=False)
        print(
            f"{start_val:<12.2f} | {'Класичний Ньютон':<24} | {sn:<12} | {xn:<11.6f} | "
            f"{abs(xn - x_exact):<14.6f} | {nn:<6} | {cn[0]}f + {cn[1]}f' + {cn[2]}f''"
        )
        print(
            f"{start_val:<12.2f} | {'Ньютон-Рафсон (крок)':<24} | {snr:<12} | {xnr:<11.6f} | "
            f"{abs(xnr - x_exact):<14.6f} | {nnr:<6} | {cnr[0]}f + {cnr[1]}f' + {cnr[2]}f''"
        )
    print("=" * 102 + "\n")

    
    print("=" * 98)
    print("ЗВЕДЕНА ТАБЛИЦЯ 4.1: ПОРІВНЯННЯ МЕТОДІВ ЛР 2–6 (ВАРІАНТ 2)")
    print("=" * 98)
    print(f"{'Метод':<30} | {'x*':<11} | {'|x* - x_точн|':<14} | {'Ітерацій n':<10} | {'Звернення до функцій'}")
    print("-" * 98)
    print(f"{'Дихотомія (sigma=0.01)':<30} | {-0.571766:<11.6f} | {0.000337:<14.6f} | {5:<10} | {'10 f'}")
    print(f"{'Половинний поділ (0.01)':<30} | {-0.571875:<11.6f} | {0.000446:<14.6f} | {5:<10} | {'11 f'}")
    print(f"{'Золотий переріз (eps=0.01)':<30} | {-0.570163:<11.6f} | {0.001266:<14.6f} | {7:<10} | {'9 f'}")
    print(f"{'Чисел Фібоначчі (eps=0.01)':<30} | {-0.569048:<11.6f} | {0.002381:<14.6f} | {6:<10} | {'7 f'}")
    print(f"{'Пауелл (sf=0.01, sx=0.001)':<30} | {-0.571440:<11.6f} | {0.000011:<14.6f} | {3:<10} | {'6 f'}")
    print(
        f"{'Ньютон (x0=b0, eps=0.001)':<30} | {x_nw:<11.6f} | {abs(x_nw - x_exact):<14.6f} | "
        f"{n_nw:<10} | {f'{cnt_nw[1]} f\' + {cnt_nw[2]} f\'\''}"
    )
    print(
        f"{'Ньютон-Рафсон (x0=b0, a=0.5)':<30} | {x_nr:<11.6f} | {abs(x_nr - x_exact):<14.6f} | "
        f"{n_nr:<10} | {f'{cnt_nr[0]} f + {cnt_nr[1]} f\' + {cnt_nr[2]} f\'\''}"
    )
    print("=" * 98)

    saved_path = plot_phi_and_tangents(a0, b0, x_nw, tangents_nw)
    print(f"Графік збережено у {saved_path}")
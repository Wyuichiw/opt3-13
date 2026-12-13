import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return (2 * x + 1) * (3 * x + 2) * math.cbrt(3 * x + 2)


def df(x):
    return (14 * x + 8) * math.cbrt(3 * x + 2)


def secant_bracketed(a0, b0, eps, x_exact, max_iter=100):
    ndf = 0
    rows = []
    secant_lines = []

    def eval_df(val):
        nonlocal ndf
        ndf += 1
        return df(val)

  
    xm, xk = a0, b0
    pm = eval_df(xm)
    pk = eval_df(xk)

    print("1. ПЕРЕВІРКА ЗНАКІВ НА КІНЦЯХ ІНТЕРВАЛУ СВЕННА")
    print(f"x0 = a0 = {xm:.4f} -> f'(x0) = {pm:.6f}")
    print(f"x1 = b0 = {xk:.4f} -> f'(x1) = {pk:.6f}")
    print(f"f'(x0) * f'(x1) = {pm * pk:.6f} < 0 -> {'виконано' if pm * pk < 0 else 'ПОМИЛКА'}\n")
    assert pm * pk < 0, "f' має змінювати знак на [a0, b0]"

    n_iter = 0
    x_star = None

    for k in range(1, max_iter + 1):
       
        if abs(pk - pm) <= 1e-12:
            print(f"Зупинка на кроці {k}: |f'(x_k) - f'(x_{{k-1}})| <= 1e-12 (січна горизонтальна).")
            x_star = xk
            break

     
        xn = (pk * xm - pm * xk) / (pk - pm)
       
        pn = eval_df(xn)
        fxn_disp = f(xn)  
        err_k = abs(xn - x_exact)
        n_iter = k

        if len(secant_lines) < 2:
            secant_lines.append((xm, pm, xk, pk, xn))

       
        if abs(pn) <= eps:
            action = "|f'| <= eps -> СТОП"
            rows.append((k, xm, pm, xk, pk, xn, pn, fxn_disp, err_k, action))
            x_star = xn
            break
        elif pn > 0:
            action = "f' > 0 -> x_k <- x_{k+1}"
            rows.append((k, xm, pm, xk, pk, xn, pn, fxn_disp, err_k, action))
            xk, pk = xn, pn
        else:
            action = "f' < 0 -> x_{k-1} <- x_{k+1}"
            rows.append((k, xm, pm, xk, pk, xn, pn, fxn_disp, err_k, action))
            xm, pm = xn, pn
    else:
        x_star = xk

    print("2. МЕТОД СІЧНИХ ЗА СХЕМОЮ ПОСІБНИКА (ТАБЛИЦЯ 4.11)")
    print(
        f"{'k':<3} | {'x_{k-1}':<9} | {'f\'(x_{k-1})':<11} | {'x_k':<9} | {'f\'(x_k)':<11} | "
        f"{'x_{k+1}':<9} | {'f\'(x_{k+1})':<11} | {'f(x_{k+1})':<10} | {'|x-x*|':<10} | {'Дія (крок 5)'}"
    )
    print("-" * 132)
    for r in rows:
        rk, rxm, rpm, rxk, rpk, rxn, rpn, rfx, rerr, ract = r
        print(
            f"{rk:<3} | {rxm:<9.6f} | {rpm:<11.6f} | {rxk:<9.6f} | {rpk:<11.6f} | "
            f"{rxn:<9.6f} | {rpn:<11.6f} | {rfx:<10.6f} | {rerr:<10.2e} | {ract}"
        )
    print("-" * 132)
    print(
        f"=> x* = {x_star:.6f}, f(x*) = {f(x_star):.6f}, похибка |x* - x*_точн| = {abs(x_star - x_exact):.6f}, "
        f"ітерацій n = {n_iter}, Nf' = {ndf} (перевірка n + 2 = {n_iter + 2}), Nf = 0, Nf'' = 0\n"
    )
    return x_star, n_iter, ndf, abs(x_star - x_exact), secant_lines


def pure_secant(a0, b0, eps, x_exact, max_iter=100):
    ndf = 0
    rows = []

    def eval_df(val):
        nonlocal ndf
        ndf += 1
        return df(val)

    xm, xk = a0, b0
    pm = eval_df(xm)
    pk = eval_df(xk)

    n_iter = 0
    x_star = None

    for k in range(1, max_iter + 1):
        if abs(pk - pm) <= 1e-12:
            x_star = xk
            break
        xn = (pk * xm - pm * xk) / (pk - pm)
        pn = eval_df(xn)
        n_iter = k
        rows.append((k, xm, xk, xn, pn, abs(xn - x_exact)))
        if abs(pn) <= eps:
            x_star = xn
            break
        
        xm, pm, xk, pk = xk, pk, xn, pn
    else:
        x_star = xk

    print("3. ЕКСПЕРИМЕНТ: «ЧИСТІ» СІЧНІ (БЕЗ ПЕРЕПОЗНАЧЕННЯ ЗА ЗНАКОМ)")
    print(f"{'k':<3} | {'x_{k-1}':<10} | {'x_k':<10} | {'x_{k+1}':<10} | {'f\'(x_{k+1})':<12} | {'|x_{k+1} - x*_точн|'}")
    print("-" * 74)
    for rk, rxm, rxk, rxn, rpn, rerr in rows:
        print(f"{rk:<3} | {rxm:<10.6f} | {rxk:<10.6f} | {rxn:<10.6f} | {rpn:<12.6f} | {rerr:<12.2e}")
    print("-" * 74)
    print(
        f"=> x* = {x_star:.6f}, похибка = {abs(x_star - x_exact):.6f}, "
        f"ітерацій n = {n_iter}, Nf' = {ndf}\n"
    )
    return x_star, n_iter, ndf, abs(x_star - x_exact)


def plot_secants(a0, b0, x_star, secant_lines, filename="secant_plot.png"):
    xs = np.linspace(a0 - 0.01, b0 + 0.01, 500)
    phis = [df(val) for val in xs]

    plt.figure(figsize=(9, 5.5))
    plt.axhline(0, color="black", linewidth=1)
    plt.plot(xs, phis, label=r"$\varphi(x) = f'(x) = (14x+8)\sqrt[3]{3x+2}$", linewidth=2.2)

    colors = ["tab:orange", "tab:green"]
    labels = [
        "1-ша січна через $x_0 = -0.65$, $x_1 = -0.45$",
        "2-га січна (наступна пара точок)",
    ]

    for idx, (xm, pm, xk, pk, xn) in enumerate(secant_lines):
        x_seg = np.linspace(min(xm, xk, xn), max(xm, xk, xn), 100)
        slope = (pk - pm) / (xk - xm)
        y_seg = [pm + slope * (val - xm) for val in x_seg]
        plt.plot(x_seg, y_seg, "--", color=colors[idx], linewidth=1.8, label=labels[idx])
        plt.scatter([xm, xk], [pm, pk], color=colors[idx], s=50, zorder=4)
        plt.scatter([xn], [0], color=colors[idx], marker="x", s=70, zorder=5)

    plt.scatter([x_star], [0], color="crimson", s=75, zorder=6, label=f"Корінь $x^* \\approx {x_star:.6f}$")
    plt.title(r"Метод січних: $\varphi(x) = f'(x)$ та перші дві січні на $[a_0, b_0]$ (Варіант 2)")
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
    x_exact = -4.0 / 7.0  # -0.57142857

    x_sec, n_sec, ndf_sec, err_sec, sec_lines = secant_bracketed(a0, b0, eps, x_exact)
    x_psec, n_psec, ndf_psec, err_psec = pure_secant(a0, b0, eps, x_exact)

    print("=" * 98)
    print("4. ПОРІВНЯННЯ СХЕМИ ПОСІБНИКА ТА «ЧИСТИХ» СІЧНИХ (eps = 0.001)")
    print("=" * 98)
    print(f"{'Варіант методу січних':<34} | {'x*':<11} | {'|x* - x_точн|':<14} | {'Ітерацій n':<10} | {'Nf\''}")
    print("-" * 98)
    print(f"{'За схемою посібника (з перепозн.)':<34} | {x_sec:<11.6f} | {err_sec:<14.6f} | {n_sec:<10} | {ndf_sec}")
    print(f"{'«Чисті» січні (дві останні точки)':<34} | {x_psec:<11.6f} | {err_psec:<14.6f} | {n_psec:<10} | {ndf_psec}")
    print("=" * 98 + "\n")

    print("=" * 98)
    print("5. ЗВЕДЕНА ТАБЛИЦЯ 4.1: ПОРІВНЯННЯ МЕТОДІВ ЛР 2–7 (ВАРІАНТ 2)")
    print("=" * 98)
    print(f"{'Метод':<32} | {'x*':<11} | {'|x* - x_точн|':<14} | {'Ітерацій n':<10} | {'Звернення до функцій'}")
    print("-" * 98)
    print(f"{'Дихотомія (sigma=0.01)':<32} | {-0.571766:<11.6f} | {0.000337:<14.6f} | {5:<10} | {'10 f'}")
    print(f"{'Половинний поділ (0.01)':<32} | {-0.571875:<11.6f} | {0.000446:<14.6f} | {5:<10} | {'11 f'}")
    print(f"{'Золотий переріз (eps=0.01)':<32} | {-0.570163:<11.6f} | {0.001266:<14.6f} | {7:<10} | {'9 f'}")
    print(f"{'Чисел Фібоначчі (eps=0.01)':<32} | {-0.569048:<11.6f} | {0.002381:<14.6f} | {6:<10} | {'7 f'}")
    print(f"{'Пауелл (sf=0.01, sx=0.001)':<32} | {-0.571440:<11.6f} | {0.000011:<14.6f} | {3:<10} | {'6 f'}")
    print(f"{'Ньютон (x0=b0, eps=0.001)':<32} | {-0.571425:<11.6f} | {0.000004:<14.6f} | {3:<10} | {'4 f\' + 3 f\'\''}")
    print(f"{'Ньютон-Рафсон (x0=b0, a=0.5)':<32} | {-0.571425:<11.6f} | {0.000004:<14.6f} | {3:<10} | {'3 f + 4 f\' + 3 f\'\''}")
    print(f"{'Січні за посібником (eps=0.001)':<32} | {x_sec:<11.6f} | {err_sec:<14.6f} | {n_sec:<10} | {f'{ndf_sec} f\''}")
    print(f"{'«Чисті» січні (eps=0.001)':<32} | {x_psec:<11.6f} | {err_psec:<14.6f} | {n_psec:<10} | {f'{ndf_psec} f\''}")
    print("=" * 98)

    saved_path = plot_secants(a0, b0, x_sec, sec_lines)
    print(f"Графік збережено у {saved_path}")
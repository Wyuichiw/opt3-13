import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return (2 * x + 1) * (3 * x + 2) * math.cbrt(3 * x + 2)


def build_fibonacci_table(L0, eps):
    R = L0 / eps
    F = [0, 1, 1]
    while F[-1] < R:
        F.append(F[-1] + F[-2])
    N = len(F) - 1

    print("ТАБЛИЦЯ ПОШУКУ N (F_1 = 1, F_2 = 1)")
    print(f"L0 = {L0:.4f}, eps = {eps}, R = L0 / eps = {R:.2f}")
    print(f"{'N':<4} | {'F_N':<6} | {'F_N >= R?':<10} | {'L0 / F_N':<10}")
    print("-" * 40)
    for idx in range(1, N + 1):
        cond = "ТАК" if F[idx] >= R else "ні"
        print(f"{idx:<4} | {F[idx]:<6} | {cond:<10} | {L0 / F[idx]:<10.5f}")
    print(f"=> Обрано N = {N} (F_{N} = {F[N]} >= {R:.2f}), планові витрати Nf = N - 1 = {N - 1}\n")
    return F, N


def fibonacci_search(a, b, eps, x_exact):
    nf = 0
    points_x1 = []
    points_x2 = []
    rows = []

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    L0 = b - a
    F, N = build_fibonacci_table(L0, eps)
    delta = eps / 10.0

    m = N
    x1 = a + (F[m - 2] / F[m]) * (b - a)
    x2 = a + (F[m - 1] / F[m]) * (b - a)
    f1 = eval_f(x1)
    f2 = eval_f(x2)
    points_x1.append((x1, f1))
    points_x2.append((x2, f2))

    print("МЕТОД ЧИСЕЛ ФІБОНАЧЧІ")
    print(
        f"{'k':<3} | {'m':<3} | {'Дроби':<13} | {'a_k':<9} | {'b_k':<9} | "
        f"{'x1':<9} | {'x2':<9} | {'f(x1)':<10} | {'f(x2)':<10} | {'L_k':<9} | {'Рішення'}"
    )
    print("-" * 134)

    for step in range(N - 2):
        k = step + 1
        m = N - step
        Lk = b - a
        fracs = f"{F[m - 2]}/{F[m]}, {F[m - 1]}/{F[m]}"

        if f1 <= f2:
            decision = f"f1<=f2 -> b={x2:.5f}"
            if m == 3:
                decision += " (особливий крок m=3 зі зсувом)"
            rows.append((k, m, fracs, a, b, x1, x2, f1, f2, Lk, decision))

            b = x2
            if step < N - 3:
                next_m = m - 1
                if next_m > 3:
                    x2, f2 = x1, f1
                    x1 = a + (F[next_m - 2] / F[next_m]) * (b - a)
                    f1 = eval_f(x1)
                    points_x1.append((x1, f1))
                else:
                    x2 = x1 + delta
                    f2 = eval_f(x2)
                    points_x2.append((x2, f2))
        else:
            decision = f"f1>f2  -> a={x1:.5f}"
            if m == 3:
                decision += " (особливий крок m=3 зі зсувом)"
            rows.append((k, m, fracs, a, b, x1, x2, f1, f2, Lk, decision))

            a = x1
            if step < N - 3:
                next_m = m - 1
                if next_m > 3:
                  
                    x1, f1 = x2, f2
                    x2 = a + (F[next_m - 1] / F[next_m]) * (b - a)
                    f2 = eval_f(x2)
                    points_x2.append((x2, f2))
                else:
                   
                    x1, f1 = x2, f2
                    x2 = x1 + delta
                    f2 = eval_f(x2)
                    points_x2.append((x2, f2))

    for r in rows:
        rk, rm, rfr, ra, rb, rx1, rx2, rf1, rf2, rL, rdec = r
        print(
            f"{rk:<3} | {rm:<3} | {rfr:<13} | {ra:<9.5f} | {rb:<9.5f} | "
            f"{rx1:<9.5f} | {rx2:<9.5f} | {rf1:<10.6f} | {rf2:<10.6f} | {rL:<9.5f} | {rdec}"
        )

    L_final = b - a
    x_star = (a + b) / 2
    f_star = f(x_star) 
    err = abs(x_star - x_exact)
    eta = (L_final / L0) ** (1 / nf)
    theory_bound = L0 / F[N]

    print("-" * 134)
    print(f"Кінцевий інтервал: [{a:.6f}; {b:.6f}], L_кін = {L_final:.6f}")
    print(f"=> x* = {x_star:.6f}, f(x*) = {f_star:.6f}, похибка |x* - x*_точн| = {err:.6f}")
    print(f"=> Витрачено Nf = {nf} (очікувалось N - 1 = {N - 1}), eta = {eta:.4f}")
    print(f"Перевірка гарантії: L_кін = {L_final:.6f} vs L0 / F_{N} = {theory_bound:.6f} "
          f"({'виконано' if L_final <= theory_bound else 'перевищено через зсув delta'})\n")

    return x_star, f_star, N - 2, nf, L_final, err, eta, points_x1, points_x2


def golden_section(a, b, eps, x_exact):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    tau = (math.sqrt(5) - 1) / 2
    one_minus_tau = 1 - tau
    L0 = b - a

    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = eval_f(x1)
    f2 = eval_f(x2)

    k = 0
    while (b - a) > eps:
        k += 1
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = a + one_minus_tau * (b - a)
            f1 = eval_f(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = eval_f(x2)

    L_final = b - a
    x_star = (a + b) / 2
    f_star = f(x_star)
    err = abs(x_star - x_exact)
    eta = (L_final / L0) ** (1 / nf)
    return x_star, f_star, k, nf, L_final, err, eta


def plot_results(a0, b0, x_star, f_star, pts_x1, pts_x2, filename="fibonacci_plot.png"):
    xs = np.linspace(a0 - 0.03, b0 + 0.03, 500)
    ys = [f(val) for val in xs]

    plt.figure(figsize=(9, 5.5))
    plt.plot(xs, ys, label=r"$f(x) = (2x+1)(3x+2)\sqrt[3]{3x+2}$", linewidth=2)

    if pts_x1:
        plt.scatter([p[0] for p in pts_x1], [p[1] for p in pts_x1], color="tab:orange", zorder=4, label="Пробні точки $x_1$")
    if pts_x2:
        plt.scatter([p[0] for p in pts_x2], [p[1] for p in pts_x2], color="tab:green", zorder=4, label="Пробні точки $x_2$")

    plt.scatter([x_star], [f_star], color="crimson", s=70, zorder=5, label=f"Мінімум $x^* \\approx {x_star:.5f}$")
    plt.axvline(a0, color="gray", linestyle="--", linewidth=1, label=f"Інтервал Свенна [{a0}; {b0}]")
    plt.axvline(b0, color="gray", linestyle="--", linewidth=1)

    plt.title("Метод чисел Фібоначчі: цільова функція та пробні точки (Варіант 2)")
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
    eps = 0.01
    x_exact = -4.0 / 7.0  # точний мінімум -0.571429

    x_fib, f_fib, k_fib, nf_fib, L_fib, err_fib, eta_fib, pts1, pts2 = fibonacci_search(a0, b0, eps, x_exact)
    x_gs, f_gs, k_gs, nf_gs, L_gs, err_gs, eta_gs = golden_section(a0, b0, eps, x_exact)

    print("=" * 96)
    print(f"ПОРІВНЯННЯ З ЛР 3 (ЗОЛОТИЙ ПЕРЕРІЗ) НА [{a0}; {b0}] ПРИ ТОЧНОСТІ {eps}")
    print("=" * 96)
    print(f"{'Метод':<22} | {'Ітерацій':<8} | {'Nf':<5} | {'L_кін':<9} | {'|x* - x_точн|':<14} | {'eta':<8} | {'x*':<10}")
    print("-" * 96)
    print(f"{'Чисел Фібоначчі':<22} | {k_fib:<8} | {nf_fib:<5} | {L_fib:<9.5f} | {err_fib:<14.6f} | {eta_fib:<8.4f} | {x_fib:<10.6f}")
    print(f"{'Золотий переріз':<22} | {k_gs:<8} | {nf_gs:<5} | {L_gs:<9.5f} | {err_gs:<14.6f} | {eta_gs:<8.4f} | {x_gs:<10.6f}")
    print("=" * 96)

    saved_path = plot_results(a0, b0, x_fib, f_fib, pts1, pts2)
    print(f"Графік збережено у {saved_path}")
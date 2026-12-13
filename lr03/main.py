import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def f(x):
    return (2 * x + 1) * (3 * x + 2) * math.cbrt(3 * x + 2)


def svenn(x0, delta):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    x = [x0]
    f_val = [eval_f(x0)]
    k = 0
    p = 0

    current_delta = delta
    x.append(x[0] + current_delta)
    f_val.append(eval_f(x[1]))

    while True:
        if f_val[-1] < f_val[-2]:
            k += 1
            next_x = x[-1] + (2**k) * current_delta
            x.append(next_x)
            f_val.append(eval_f(next_x))
        else:
            if p == 0 and k == 0:
                p += 1
                current_delta = -current_delta
                x.pop()
                f_val.pop()
                x.append(x[0] + current_delta)
                f_val.append(eval_f(x[-1]))
            else:
                if k == 0:
                    a, b = x[0] - abs(current_delta), x[0] + abs(current_delta)
                else:
                    a, b = x[-3], x[-1]
                a, b = min(a, b), max(a, b)
                return a, b, nf


def golden_section(a, b, eps):
    nf = 0
    points_x1 = []
    points_x2 = []
    rows = []

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    tau = (math.sqrt(5) - 1) / 2  # ~0.618034
    one_minus_tau = 1 - tau        # ~0.381966

    L0 = b - a
    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1 = eval_f(x1)
    f2 = eval_f(x2)
    points_x1.append((x1, f1))
    points_x2.append((x2, f2))

    k = 0
    print("МЕТОД ЗОЛОТОГО ПЕРЕРІЗУ")
    print(f"tau = {tau:.6f}, 1 - tau = {one_minus_tau:.6f}, eps = {eps}")
    print(
        f"{'k':<3} | {'a_k':<9} | {'b_k':<9} | {'x1':<9} | {'x2':<9} | "
        f"{'f(x1)':<10} | {'f(x2)':<10} | {'L_k':<9} | {'Рішення'}"
    )
    print("-" * 115)

    while (b - a) > eps:
        k += 1
        Lk = b - a
        if f1 <= f2:
            decision = f"f1<=f2 -> b={x2:.5f}, успадк. x2<-x1"
            rows.append((k, a, b, x1, x2, f1, f2, Lk, decision))
            b = x2
            x2, f2 = x1, f1
            x1 = a + one_minus_tau * (b - a)
            f1 = eval_f(x1)
            points_x1.append((x1, f1))
        else:
            decision = f"f1>f2  -> a={x1:.5f}, успадк. x1<-x2"
            rows.append((k, a, b, x1, x2, f1, f2, Lk, decision))
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)
            f2 = eval_f(x2)
            points_x2.append((x2, f2))

    Lk_final = b - a
    rows.append((k + 1, a, b, x1, x2, f1, f2, Lk_final, f"L={Lk_final:.5f}<=eps -> СТОП"))

    for r in rows:
        rk, ra, rb, rx1, rx2, rf1, rf2, rL, rdec = r
        print(
            f"{rk:<3} | {ra:<9.5f} | {rb:<9.5f} | {rx1:<9.5f} | {rx2:<9.5f} | "
            f"{rf1:<10.6f} | {rf2:<10.6f} | {rL:<9.5f} | {rdec}"
        )

    x_star = (a + b) / 2
    f_star = f(x_star)  # не враховується у Nf алгоритму
    eta = (Lk_final / L0) ** (1 / nf)

    print("-" * 115)
    print(f"=> x* = {x_star:.6f}, f(x*) = {f_star:.6f}, ітерацій стиснення = {k}, Nf = {nf}, eta = {eta:.4f}\n")
    return x_star, f_star, k, nf, L0, Lk_final, eta, points_x1, points_x2


def dichotomy(a, b, sigma, eps):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    k = 0
    L0 = b - a
    L = L0
    while L > sigma:
        k += 1
        x1 = (a + b) / 2 - eps / 2
        x2 = x1 + eps
        f1 = eval_f(x1)
        f2 = eval_f(x2)
        if f1 < f2:
            b = x2
        else:
            a = x1
        L = b - a

    x_star = (a + b) / 2
    f_star = f(x_star)
    eta = (L / L0) ** (1 / nf)
    return x_star, f_star, k, nf, eta


def half_division(a, b, sigma):
    nf = 0

    def eval_f(val):
        nonlocal nf
        nf += 1
        return f(val)

    k = 0
    L0 = b - a
    L = L0
    xm = (a + b) / 2
    fm = eval_f(xm)

    while L > sigma:
        k += 1
        x1 = a + L / 4
        x2 = b - L / 4
        f1 = eval_f(x1)
        f2 = eval_f(x2)
        if f1 < fm:
            b = xm
            xm = x1
            fm = f1
        elif f2 < fm:
            a = xm
            xm = x2
            fm = f2
        else:
            a = x1
            b = x2
        L = b - a

    x_star = (a + b) / 2
    f_star = f(x_star)
    eta = (L / L0) ** (1 / nf)
    return x_star, f_star, k, nf, eta


def plot_results(a0, b0, x_star, f_star, pts_x1, pts_x2, filename="golden_section_plot.png"):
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

    plt.title("Метод золотого перерізу: цільова функція та пробні точки (Варіант 2)")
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
    x0 = -0.55
    delta = 0.1
    eps = 0.01

    a0, b0, nf_svenn = svenn(x0, delta)
    x_gs, f_gs, k_gs, nf_gs, L0, Ln_gs, eta_gs, pts1, pts2 = golden_section(a0, b0, eps)
    x_di, f_di, k_di, nf_di, eta_di = dichotomy(a0, b0, sigma=eps, eps=eps / 10)
    x_hd, f_hd, k_hd, nf_hd, eta_hd = half_division(a0, b0, sigma=eps)

    print("=" * 82)
    print(f"ПОРІВНЯННЯ МЕТОДІВ НА [{a0:.2f}; {b0:.2f}] ПРИ ТОЧНОСТІ {eps}")
    print("=" * 82)
    print(f"{'Метод':<24} | {'Ітерацій':<8} | {'Nf':<5} | {'eta':<8} | {'x*':<11} | {'f(x*)':<12}")
    print("-" * 82)
    print(f"{'Золотий переріз':<24} | {k_gs:<8} | {nf_gs:<5} | {eta_gs:<8.4f} | {x_gs:<11.6f} | {f_gs:<12.6f}")
    print(f"{'Дихотомія':<24} | {k_di:<8} | {nf_di:<5} | {eta_di:<8.4f} | {x_di:<11.6f} | {f_di:<12.6f}")
    print(f"{'Половинний поділ':<24} | {k_hd:<8} | {nf_hd:<5} | {eta_hd:<8.4f} | {x_hd:<11.6f} | {f_hd:<12.6f}")
    print("=" * 82)

    saved_path = plot_results(a0, b0, x_gs, f_gs, pts1, pts2)
    print(f"Графік збережено у {saved_path}")
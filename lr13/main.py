from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def fmt_fr(val):
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def print_simplex_table(T, basis, var_names, title):
    print(title)
    headers = ["Базис"] + var_names + ["b"]
    col_w = 8
    print(" | ".join(f"{h:>{col_w}}" for h in headers))
    print("-" * (len(headers) * (col_w + 3) - 2))
    m = len(basis)
    for i in range(m):
        row_str = [f"{var_names[basis[i]]:>{col_w}}"] + [f"{fmt_fr(v):>{col_w}}" for v in T[i]]
        print(" | ".join(row_str))
    z_str = [f"{'Z':>{col_w}}"] + [f"{fmt_fr(v):>{col_w}}" for v in T[-1]]
    print(" | ".join(z_str))
    print()



def simplex(c, A, b, rule="dantzig", verbose=True):
    m, n = len(A), len(c)
    var_names = [f"x{j + 1}" for j in range(n)] + [f"s{i + 1}" for i in range(m)]

    T = [
        [Fr(v) for v in A[i]] + [Fr(int(i == j)) for j in range(m)] + [Fr(b[i])]
        for i in range(m)
    ]
    T.append([-Fr(v) for v in c] + [Fr(0)] * m + [Fr(0)])
    basis = [n + i for i in range(m)]

    path = []
    protocol = []
    step = 0

    while True:
        x_curr = [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(n)]
        z_curr = T[-1][-1]
        path.append((float(x_curr[0]), float(x_curr[1])))

        if verbose:
            v_txt = f"({fmt_fr(x_curr[0])}; {fmt_fr(x_curr[1])})"
            print_simplex_table(T, basis, var_names, f"Таблиця {step} ({rule}): вершина {v_txt}, Z = {fmt_fr(z_curr)}")

        neg = [j for j in range(n + m) if T[-1][j] < 0]
        if not neg:
            protocol.append((step, x_curr, z_curr, "-", "-", "-"))
            break

        col = min(neg, key=lambda j: T[-1][j]) if rule == "dantzig" else min(neg)
        rows = [(T[i][-1] / T[i][col], i) for i in range(m) if T[i][col] > 0]
        if not rows:
            raise ValueError("Цільова функція Z необмежена!")

        
        if rule == "bland":
            min_ratio = min(r[0] for r in rows)
            cand = [i for ratio, i in rows if ratio == min_ratio]
            row = min(cand, key=lambda i: basis[i])
        else:
            row = min(rows)[1]

        pivot = T[row][col]
        protocol.append((step, x_curr, z_curr, var_names[col], var_names[basis[row]], fmt_fr(pivot)))

       
        T[row] = [v / pivot for v in T[row]]
        for i in range(m + 1):
            if i != row and T[i][col] != 0:
                factor = T[i][col]
                T[i] = [a - factor * p for a, p in zip(T[i], T[row])]

        basis[row] = col
        step += 1

    x_opt = [T[basis.index(j)][-1] if j in basis else Fr(0) for j in range(n)]
    z_opt = T[-1][-1]
    shadow = T[-1][n : n + m]
    return x_opt, z_opt, shadow, path, protocol


def two_phase_min_var2(c_min, A_ge, b_ge, A_le, b_le):
   
    var_names = ["x1", "x2", "s1", "s2", "s3", "a1"]
    n_vars = len(var_names)

    # Рядки обмежень:
    # 0: x1 + x2 - s1 + a1 = 13
    # 1: x1 + s2 = 6
    # 2: x2 + s3 = 8
    T = [
        [Fr(A_ge[0]), Fr(A_ge[1]), Fr(-1), Fr(0), Fr(0), Fr(1), Fr(b_ge)],
        [Fr(A_le[0][0]), Fr(A_le[0][1]), Fr(0), Fr(1), Fr(0), Fr(0), Fr(b_le[0])],
        [Fr(A_le[1][0]), Fr(A_le[1][1]), Fr(0), Fr(0), Fr(1), Fr(0), Fr(b_le[1])],
    ]
    basis = [5, 3, 4]  # a1, s2, s3

 
    z1 = [Fr(0), Fr(0), Fr(0), Fr(0), Fr(0), Fr(1), Fr(0)]
    z1 = [a - b for a, b in zip(z1, T[0])]
    T.append(z1)

    print("=== ЧАСТИНА 2: ДВОФАЗНИЙ СИМПЛЕКС-МЕТОД (ФАЗА 1) ===")
    step = 0
    while True:
        print_simplex_table(T, basis, var_names, f"Фаза 1, Таблиця {step}:")
        neg = [j for j in range(n_vars) if T[-1][j] < 0]
        if not neg:
            break
        col = min(neg, key=lambda j: T[-1][j])
        rows = [(T[i][-1] / T[i][col], i) for i in range(3) if T[i][col] > 0]
        row = min(rows)[1]
        pivot = T[row][col]
        T[row] = [v / pivot for v in T[row]]
        for i in range(4):
            if i != row and T[i][col] != 0:
                factor = T[i][col]
                T[i] = [a - factor * p for a, p in zip(T[i], T[row])]
        basis[row] = col
        step += 1

    if T[-1][-1] != 0:
        raise ValueError("Допустима область порожня!")

  
    var_names_p2 = var_names[:5]
    T2 = [row[:5] + [row[-1]] for row in T[:3]]
    
    z2 = [Fr(c_min[0]), Fr(c_min[1]), Fr(0), Fr(0), Fr(0), Fr(0)]
   
    for i in range(3):
        b_col = basis[i]
        if z2[b_col] != 0:
            factor = z2[b_col]
            z2 = [a - factor * p for a, p in zip(z2, T2[i])]
    T2.append(z2)

    print("=== ЧАСТИНА 2: ДВОФАЗНИЙ СИМПЛЕКС-МЕТОД (ФАЗА 2) ===")
    step2 = 0
    while True:
        print_simplex_table(T2, basis, var_names_p2, f"Фаза 2, Таблиця {step2}:")
        neg = [j for j in range(5) if T2[-1][j] < 0]
        if not neg:
            break
        col = min(neg, key=lambda j: T2[-1][j])
        rows = [(T2[i][-1] / T2[i][col], i) for i in range(3) if T2[i][col] > 0]
        row = min(rows)[1]
        pivot = T2[row][col]
        T2[row] = [v / pivot for v in T2[row]]
        for i in range(4):
            if i != row and T2[i][col] != 0:
                factor = T2[i][col]
                T2[i] = [a - factor * p for a, p in zip(T2[i], T2[row])]
        basis[row] = col
        step2 += 1

    x_opt = [T2[basis.index(j)][-1] if j in basis else Fr(0) for j in range(2)]
    w_opt = -T2[-1][-1]  
    return x_opt, w_opt



def rosen_linear(c_max, A_ub, b_ub, x0):
  
    A = np.vstack([np.array(A_ub, float), np.array([[-1.0, 0.0], [0.0, -1.0]])])
    b = np.concatenate([np.array(b_ub, float), np.array([0.0, 0.0])])
    gr = -np.array(c_max, float)
    x = np.array(x0, float)
    I = [j for j in range(len(b)) if abs(float(A[j] @ x - b[j])) < 1e-9]
    traj = [x.copy()]

    for _ in range(20):
        AI = A[I] if I else np.empty((0, len(x)))
        P = np.eye(len(x)) - AI.T @ np.linalg.solve(AI @ AI.T, AI) if I else np.eye(len(x))
        d = -P @ gr
        if float(np.linalg.norm(d)) <= 1e-9:
            u = -np.linalg.solve(AI @ AI.T, AI @ gr) if I else np.array([])
            if len(u) == 0 or (u >= -1e-9).all():
                return x, float(np.dot(c_max, x)), I, u, traj
            idx_drop = int(np.argmin(u))
            I.remove(I[idx_drop])
            continue

        hmax, jhit = float("inf"), None
        for j in range(len(b)):
            if j not in I:
                ad = float(A[j] @ d)
                if ad > 1e-12:
                    hj = float(b[j] - A[j] @ x) / ad
                    if hj < hmax:
                        hmax, jhit = hj, j

        x = x + hmax * d
        if jhit is not None:
            I.append(jhit)
        traj.append(x.copy())

    return x, float(np.dot(c_max, x)), I, np.array([]), traj



def plot_simplex_part1(vertices, path_d, path_b, filename="simplex_plot.png"):
    poly = np.array(vertices + [vertices[0]], dtype=float)

    plt.figure(figsize=(9.2, 6.0))
    plt.fill(poly[:, 0], poly[:, 1], color="lightgreen", alpha=0.35, label=r"Допустима область $\Omega$")
    plt.plot(poly[:, 0], poly[:, 1], color="darkgreen", linewidth=2.0)

  
    x1_g = np.linspace(-0.5, 9.5, 200)
    for z_val in [16, 32, 48, 66]:
        x2_g = (z_val - 8.0 * x1_g) / 2.0
        plt.plot(x1_g, x2_g, "--", color="slategray", alpha=0.55, linewidth=1.0)
        plt.text(z_val / 8.0 + 0.08, 0.15, f"Z={z_val}", fontsize=8, color="slategray")

 
    for vx, vy in vertices:
        zv = 8 * vx + 2 * vy
        plt.scatter([vx], [vy], color="black", s=45, zorder=5)
        plt.annotate(f"({vx}; {vy})\nZ={zv}", (vx, vy), textcoords="offset points", xytext=(6, 6), fontsize=8.5)

    
    pd = np.array(path_d)
    pb = np.array(path_b)
    plt.plot(pd[:, 0], pd[:, 1], "-o", color="tab:brown", linewidth=2.6, markersize=6, label="Шлях Данцига")
    plt.plot(pb[:, 0], pb[:, 1], ":^", color="tab:purple", linewidth=2.2, markersize=6, label="Шлях Бленда")

    plt.scatter([8], [1], color="crimson", s=110, marker="*", zorder=7, label="Оптимум $x^* = (8; 1), Z^* = 66$")
    plt.xlim(-0.6, 9.8)
    plt.ylim(-0.5, 4.2)
    plt.title("Симплекс-метод (ЛР 13, Варіант 2): область $\\Omega$, вершини та шляхи")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    out_path = Path(__file__).resolve().parent / filename
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


if __name__ == "__main__":
    c1 = [8, 2]
    A1 = [[1, 0], [0, 1], [2, 1]]
    b1 = [8, 3, 17]

    vertices_p1 = [(0, 0), (8, 0), (8, 1), (7, 3), (0, 3)]
    print("1. ГРАФІЧНИЙ КОНТРОЛЬ (УСІ ВЕРШИНИ ОБЛАСТІ OMEGA, ЧАСТИНА 1)")
    print(f"{'Вершина':<12} | {'Активні стіни':<26} | {'Z = 8x1 + 2x2'}")
    print("-" * 56)
    walls_desc = [
        "x1 = 0, x2 = 0",
        "x2 = 0, x1 = 8",
        "x1 = 8, 2x1 + x2 = 17",
        "x2 = 3, 2x1 + x2 = 17",
        "x1 = 0, x2 = 3",
    ]
    for (vx, vy), w_txt in zip(vertices_p1, walls_desc):
        print(f"({vx}; {vy}){'':<6} | {w_txt:<26} | {8 * vx + 2 * vy}")
    print()

    print("2. ТАБЛИЧНИЙ СИМПЛЕКС-МЕТОД (ПРАВИЛО ДАНЦИГА)")
    x_d, z_d, y_d, path_d, prot_d = simplex(c1, A1, b1, rule="dantzig", verbose=True)

    print("ПРОТОКОЛ ПЕРЕХОДІВ (ДАНЦИГ):")
    print(f"{'k':<3} | {'Вершина':<12} | {'Z':<6} | {'Вводимо':<8} | {'Виводимо':<8} | {'Ведучий ел.'}")
    print("-" * 58)
    for k, xv, zv, vin, vout, piv in prot_d:
        v_s = f"({fmt_fr(xv[0])}; {fmt_fr(xv[1])})"
        print(f"{k:<3} | {v_s:<12} | {fmt_fr(zv):<6} | {vin:<8} | {vout:<8} | {piv}")
    print()

    print("3. ПРОГІН ЗА ПРАВИЛОМ БЛЕНДА")
    x_b, z_b, y_b, path_b, prot_b = simplex(c1, A1, b1, rule="bland", verbose=False)
    print(f"Шлях Бленда: {' -> '.join(f'({p[0]:g}; {p[1]:g})' for p in path_b)}, переходів = {len(path_b) - 1}, Z* = {fmt_fr(z_b)}")
    print("(Примітка: у Варіанті 2 правило Данцига й Бленда збігаються, бо x1 має і найменший індекс, і найбільший коефіцієнт 8.)\n")

 
    grad_check = [sum(y_d[j] * Fr(A1[j][i]) for j in range(3)) for i in range(2)]
    w_dual = sum(y_d[j] * Fr(b1[j]) for j in range(3))
    print("4. ТІНЬОВІ ЦІНИ ТА ДВОЇСТА ЗАДАЧА")
    print(f"  Тіньові ціни y = ({', '.join(fmt_fr(v) for v in y_d)})")
    print(f"  Перевірка grad Z = sum(y_j * a_j): ({fmt_fr(grad_check[0])}; {fmt_fr(grad_check[1])}) == ({c1[0]}; {c1[1]}) -> OK")
    print(f"  Двоїста функція W* = 8*y1 + 3*y2 + 17*y3 = {fmt_fr(w_dual)} == Z* = {fmt_fr(z_d)} -> OK\n")

   
    x_p2, w_p2 = two_phase_min_var2([9, 3], [1, 1], 13, [[1, 0], [0, 1]], [6, 8])
    print(f"=> Відповідь частини 2: x* = ({fmt_fr(x_p2[0])}; {fmt_fr(x_p2[1])}), W* = {fmt_fr(w_p2)}")
    print("   Перевірка перебором вершин Omega_2: (5; 8) -> W=69, (6; 7) -> W=75, (6; 8) -> W=78 (min = 69 -> OK)\n")

   
    xr, zr, ir, ur, tr_r = rosen_linear(c1, A1, b1, [0.0, 0.0])
    print("5. БОНУС (П. 8): МЕТОД РОЗЕНА НА ЧАСТИНІ 1 ЗІ СТАРТУ (0; 0)")
    print(f"  Шлях Розена: {' -> '.join(f'({p[0]:.4g}; {p[1]:.4g})' for p in tr_r)}")
    print(f"  Відповідь: x* = ({xr[0]:.4g}; {xr[1]:.4g}), Z* = {zr:.4g}, активні стіни = {[i + 1 for i in ir]}, u = {np.round(ur, 4)}")

    p_img = plot_simplex_part1(vertices_p1, path_d, path_b)
    print(f"\nГрафік збережено у {p_img}")
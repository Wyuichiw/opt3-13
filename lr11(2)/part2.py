import math
import numpy as np



def F_var2(x):
    x1, x2 = float(x[0]), float(x[1])
    return 2.0 * x1**2 + 3.0 * x2**2 + 2.0 * x1 * x2 - 4.0 * x1 + 3.0 * x2


def grad_var2(x):
    x1, x2 = float(x[0]), float(x[1])
    return np.array([4.0 * x1 + 2.0 * x2 - 4.0, 6.0 * x2 + 2.0 * x1 + 3.0], dtype=float)


# Обмеження 1: x1 - x2 >= 5  <=>  5 - x1 + x2 <= 0
def g1(x):
    return 5.0 - float(x[0]) + float(x[1])


def grad_g1(x):
    return np.array([-1.0, 1.0], dtype=float)


# Обмеження 2: x1 <= 2  <=>  x1 - 2 <= 0
def g2(x):
    return float(x[0]) - 2.0


def grad_g2(x):
    return np.array([1.0, 0.0], dtype=float)


# Коло: x1^2 + x2^2 >= 9  <=>  9 - x1^2 - x2^2 <= 0
def g_circle(x):
    x1, x2 = float(x[0]), float(x[1])
    return 9.0 - x1**2 - x2**2


def grad_g_circle(x):
    x1, x2 = float(x[0]), float(x[1])
    return np.array([-2.0 * x1, -2.0 * x2], dtype=float)



def penalty(F_func, gradF_func, ineq_cons, eq_cons, r):
    def Phi(x):
        p_in = sum(max(0.0, g(x)) ** 2 for g, _ in ineq_cons)
        p_eq = sum(h(x) ** 2 for h, _ in eq_cons)
        return F_func(x) + r * (p_in + p_eq)

    def gradPhi(x):
        v = np.array(gradF_func(x), dtype=float)
        for g, gg in ineq_cons:
            s = max(0.0, g(x))
            if s > 0.0:
                v += 2.0 * r * s * np.array(gg(x), dtype=float)
        for h, gh in eq_cons:
            hv = h(x)
            v += 2.0 * r * hv * np.array(gh(x), dtype=float)
        return v

    return Phi, gradPhi


def barrier(F_func, gradF_func, ineq_cons, mu):
    def Phi(x):
        gs = [g(x) for g, _ in ineq_cons]
        if max(gs) >= 0.0:
            return float("inf")
        return F_func(x) - mu * sum(math.log(-v) for v in gs)

    def gradPhi(x):
        v = np.array(gradF_func(x), dtype=float)
        for g, gg in ineq_cons:
            v += (-mu / g(x)) * np.array(gg(x), dtype=float)
        return v

    return Phi, gradPhi



def svenn_1d(phi, delta0=0.01):
    h_prev = 0.0
    f_prev = phi(h_prev)

    step = delta0
    h_curr = step
    f_curr = phi(h_curr)
    if math.isinf(f_curr) or f_curr >= f_prev:
        return 0.0, h_curr

    while True:
        step *= 2.0
        h_next = h_curr + step
        f_next = phi(h_next)
        if math.isinf(f_next) or f_next >= f_curr:
            return h_prev, h_next
        h_prev, f_prev = h_curr, f_curr
        h_curr, f_curr = h_next, f_next


def golden_1d(phi, a, b, eps=1e-6):
    tau = (math.sqrt(5.0) - 1.0) / 2.0
    one_minus_tau = 1.0 - tau

    x1 = a + one_minus_tau * (b - a)
    x2 = a + tau * (b - a)
    f1, f2 = phi(x1), phi(x2)

    while (b - a) > eps:
        if math.isinf(f1) or f1 <= f2:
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


def fletcher_reeves(F_func, grad_func, x0, eps=0.01, restart_n=2, max_iter=2000):
    x = np.array(x0, dtype=float)
    g = grad_func(x)
    d = -g.copy()
    nf, ng = 0, 1

    k = 0
    while k < max_iter:
        if float(np.linalg.norm(g, ord=2)) <= eps:
            break
        h, nf_ls = line_search(F_func, x, d, delta0=0.01, eps=1e-6)
        nf += nf_ls
        x = x + h * d
        g_new = grad_func(x)
        ng += 1

        denom = float(np.dot(g, g))
        beta = float(np.dot(g_new, g_new) / denom) if denom > 0 else 0.0
        if restart_n is not None and (k + 1) % restart_n == 0:
            beta = 0.0
        d = -g_new + beta * d
        g = g_new
        k += 1

    return {"x_star": x, "n": k, "nf": nf, "ng": ng}


def spherical_lr8(F_func, grad_func, x0, h0=1.0, eps=0.01, h_min=1e-10, max_iter=5000):
    x = np.array(x0, dtype=float)
    fx = F_func(x)
    nf, ng = 1, 0
    h = float(h0)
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
        n_iter = k

    return {"x_star": x, "n": n_iter, "nf": nf, "ng": ng}



def run_sumt(F_func, gradF_func, ineq_cons, eq_cons, x0, r0=1.0, c=10.0, eps_out=0.01, eps_in=0.01, max_outer=25):
    x = np.array(x0, dtype=float)
    r = float(r0)
    rows = []
    nf_tot, ng_tot = 0, 0

    for k in range(1, max_outer + 1):
        Phi, gradPhi = penalty(F_func, gradF_func, ineq_cons, eq_cons, r)
        res = fletcher_reeves(Phi, gradPhi, x, eps=eps_in, restart_n=2)
        x = res["x_star"]
        nf_tot += res["nf"]
        ng_tot += res["ng"]

        s_in = [max(0.0, g(x)) for g, _ in ineq_cons]
        s_eq = [h(x) for h, _ in eq_cons]
        P_val = sum(v**2 for v in s_in) + sum(v**2 for v in s_eq)
        rP = r * P_val
        lams = [2.0 * r * v for v in s_in] + [2.0 * r * v for v in s_eq]
        max_viol = max([0.0] + s_in + [abs(v) for v in s_eq])

        rows.append({
            "k": k, "r": r, "x": x.copy(), "F": F_func(x),
            "s_in": s_in, "s_eq": s_eq, "max_viol": max_viol,
            "rP": rP, "lams": lams,
            "n_in": res["n"], "nf_in": res["nf"], "ng_in": res["ng"],
            "nf_tot": nf_tot, "ng_tot": ng_tot,
        })
        if rP <= eps_out:
            break
        r *= c

    return rows


def run_barrier(F_func, gradF_func, ineq_cons, x0, mu0=10.0, c=10.0, eps=0.01, max_outer=15):
    x = np.array(x0, dtype=float)
    assert max(g(x) for g, _ in ineq_cons) < 0.0, "Старт для бар'єра має бути строго всередині Omega"
    mu = float(mu0)
    rows = []
    nf_tot, ng_tot = 0, 0

    for k in range(1, max_outer + 1):
        Phi, gradPhi = barrier(F_func, gradF_func, ineq_cons, mu)
        res = fletcher_reeves(Phi, gradPhi, x, eps=eps, restart_n=2)
        x = res["x_star"]
        nf_tot += res["nf"]
        ng_tot += res["ng"]

        gs = [g(x) for g, _ in ineq_cons]
        lams = [-mu / v for v in gs]
        rows.append({
            "k": k, "mu": mu, "x": x.copy(), "F": F_func(x),
            "gs": gs, "lams": lams,
            "n_in": res["n"], "nf_in": res["nf"], "ng_in": res["ng"],
            "nf_tot": nf_tot, "ng_tot": ng_tot,
        })
        if mu * len(ineq_cons) <= eps:
            break
        mu /= c

    return rows


if __name__ == "__main__":
    x0 = np.array([5.0, -6.0], dtype=float)
    x_star_1 = np.array([41.0 / 14.0, -29.0 / 14.0], dtype=float)
    F_star_1 = -1.0 / 28.0
    summary = []

   
    print("1. ВПЛИВ МНОЖНИКА c (r0 = 1, eps = 0.01, обмеження x1 - x2 >= 5)")
    print(f"{'c':<5} | {'Зовн.ітер':<9} | {'Кінц. r':<9} | {'N_Phi':<6} | {'N_grad':<6} | {'Порушення':<10} | {'x (x1; x2)'}")
    print("-" * 82)
    rows_c10 = None
    for c_val in [2.0, 4.0, 10.0, 100.0]:
        rows = run_sumt(F_var2, grad_var2, [(g1, grad_g1)], [], x0, r0=1.0, c=c_val, eps_out=0.01, eps_in=0.01)
        if c_val == 10.0:
            rows_c10 = rows
        last = rows[-1]
        print(
            f"{c_val:<5g} | {len(rows):<9} | {last['r']:<9g} | {last['nf_tot']:<6} | {last['ng_tot']:<6} | "
            f"{last['max_viol']:<10.6f} | ({last['x'][0]:.5f}; {last['x'][1]:.5f})"
        )
    print()

    
    print("2. ВПЛИВ ВНУТРІШНЬОЇ ТОЧНОСТІ eps_in (r0 = 1, c = 10, eps_out = 0.01)")
    print(f"{'eps_in':<7} | {'Зовн.':<5} | {'N_Phi':<6} | {'N_grad':<6} | {'x(r_кінц)':<20} | {'||x - x*||':<10} | {'Порушення'}")
    print("-" * 84)
    for e_in in [0.1, 0.01, 0.001]:
        rows = run_sumt(F_var2, grad_var2, [(g1, grad_g1)], [], x0, r0=1.0, c=10.0, eps_out=0.01, eps_in=e_in)
        last = rows[-1]
        err_x = float(np.linalg.norm(last["x"] - x_star_1))
        print(
            f"{e_in:<7g} | {len(rows):<5} | {last['nf_tot']:<6} | {last['ng_tot']:<6} | "
            f"({last['x'][0]:>8.5f}; {last['x'][1]:>8.5f}) | {err_x:<10.6f} | {last['max_viol']:.6f}"
        )
    print()

   
    rows_eq = run_sumt(F_var2, grad_var2, [], [(g1, grad_g1)], x0, r0=1.0, c=10.0, eps_out=0.01, eps_in=0.01)
    print("3. ОБМЕЖЕННЯ-РІВНІСТЬ h(x) = 5 - x1 + x2 = 0 (штраф r * h^2 без зрізки)")
    print(f"{'r':<7} | {'x(r)':<20} | {'h(x(r))':<10} | {'F(x(r))':<10} | {'Ітер./N_Phi'}")
    print("-" * 68)
    for r_row in rows_eq:
        print(
            f"{r_row['r']:<7g} | ({r_row['x'][0]:>8.5f}; {r_row['x'][1]:>8.5f}) | "
            f"{r_row['s_eq'][0]:<10.6f} | {r_row['F']:<10.5f} | {r_row['n_in']}/{r_row['nf_in']}"
        )
    last_eq = rows_eq[-1]
    print(f"=> Разом: зовн. ітер = {len(rows_eq)}, N_Phi = {last_eq['nf_tot']}, N_grad = {last_eq['ng_tot']}\n")

    
    rows_bar = run_barrier(F_var2, grad_var2, [(g1, grad_g1)], x0, mu0=10.0, c=10.0, eps=0.01)
    print("4. ЛОГАРИФМІЧНИЙ БАР'ЄР (старт x0 = (5; -6), g1(x0) = -6 < 0, mu = 10 -> 0.01)")
    print(f"{'k':<2} | {'mu':<6} | {'x(mu)':<20} | {'g1(x)':<10} | {'F(x)':<10} | {'F - F*':<9} | {'-mu/g->lam':<10} | {'Ітер./N_Phi'}")
    print("-" * 92)
    for b_row in rows_bar:
        print(
            f"{b_row['k']:<2} | {b_row['mu']:<6g} | ({b_row['x'][0]:>8.5f}; {b_row['x'][1]:>8.5f}) | "
            f"{b_row['gs'][0]:<10.6f} | {b_row['F']:<10.5f} | {b_row['F'] - F_star_1:<9.5f} | "
            f"{b_row['lams'][0]:<10.4f} | {b_row['n_in']}/{b_row['nf_in']}"
        )
    last_bar = rows_bar[-1]
    last_ext = rows_c10[-1]
    print(
        f"=> Двостороння оцінка F*: {last_ext['F']:.5f} <= F* = {F_star_1:.5f} <= {last_bar['F']:.5f} "
        f"(N_Phi бар'єр = {last_bar['nf_tot']}, N_grad = {last_bar['ng_tot']})\n"
    )

    rows_2c = run_sumt(F_var2, grad_var2, [(g1, grad_g1), (g2, grad_g2)], [], x0, r0=1.0, c=10.0, eps_out=0.01, eps_in=0.01)
    print("5. ДВА ОБМЕЖЕННЯ: g1 = 5 - x1 + x2 <= 0, g2 = x1 - 2 <= 0 (точно: x*=(2;-3), F*=6, lam=(11;13))")
    print(f"{'r':<7} | {'x(r)':<20} | {'s1':<9} | {'s2':<9} | {'F(x)':<9} | {'r*P':<9} | {'2r*s1':<7} | {'2r*s2':<7} | {'Іт./N_Phi'}")
    print("-" * 105)
    for row in rows_2c:
        print(
            f"{row['r']:<7g} | ({row['x'][0]:>8.5f}; {row['x'][1]:>8.5f}) | "
            f"{row['s_in'][0]:<9.6f} | {row['s_in'][1]:<9.6f} | {row['F']:<9.4f} | {row['rP']:<9.5f} | "
            f"{row['lams'][0]:<7.2f} | {row['lams'][1]:<7.2f} | {row['n_in']}/{row['nf_in']}"
        )
    print()

   
    rows_c_p = run_sumt(F_var2, grad_var2, [(g_circle, grad_g_circle)], [], np.array([5.0, -6.0]), r0=1.0, c=10.0)
    rows_c_m = run_sumt(F_var2, grad_var2, [(g_circle, grad_g_circle)], [], np.array([-5.0, 6.0]), r0=1.0, c=10.0)
    print("6. КРИВА МЕЖА (КОЛО): x1^2 + x2^2 >= 9 З ДВОХ СТАРТІВ")
    for lbl, r_list in [("Старт ( 5; -6)", rows_c_p), ("Старт (-5;  6)", rows_c_m)]:
        lc = r_list[-1]
        norm_x = float(np.linalg.norm(lc["x"]))
        print(
            f"  {lbl}: зовн.ітер={len(r_list)}, r_кінц={lc['r']:g}, x=({lc['x'][0]:.5f}; {lc['x'][1]:.5f}), "
            f"||x||={norm_x:.5f}, s={lc['max_viol']:.6f}, F={lc['F']:.5f}, lam={lc['lams'][0]:.4f}, N_Phi={lc['nf_tot']}"
        )
    print()

    
    Phi_100, gradPhi_100 = penalty(F_var2, grad_var2, [(g1, grad_g1)], [], 100.0)
    res_fr_100 = fletcher_reeves(Phi_100, gradPhi_100, x0, eps=0.01, restart_n=2)
    res_sph_100 = spherical_lr8(Phi_100, gradPhi_100, x0, h0=1.0, eps=0.01)
    print("7. ВНУТРІШНІЙ МЕТОД ПРИ r = 100 ЗІ СТАРТУ (5; -6)")
    print(f"  Флетчер–Рівс (ЛР 9)    : ітер. = {res_fr_100['n']:<4}, N_Phi = {res_fr_100['nf']:<5}, N_grad = {res_fr_100['ng']:<4}, x = ({res_fr_100['x_star'][0]:.5f}; {res_fr_100['x_star'][1]:.5f})")
    print(f"  Сферична метрика (ЛР 8): ітер. = {res_sph_100['n']:<4}, N_Phi = {res_sph_100['nf']:<5}, N_grad = {res_sph_100['ng']:<4}, x = ({res_sph_100['x_star'][0]:.5f}; {res_sph_100['x_star'][1]:.5f})\n")

   
    print("=" * 118)
    print("8. ЗВЕДЕНА ТАБЛИЦЯ ВСІХ ПРОГОНІВ ЛР 11 (ВАРІАНТ 2)")
    print("=" * 118)
    print(f"{'Задача / Метод':<32} | {'Зовн.':<5} | {'N_Phi':<6} | {'N_grad':<6} | {'x (x1; x2)':<20} | {'Поруш. g/h':<10} | {'F(x)':<9} | {'Оцінка lam'}")
    print("-" * 118)
    table_items = [
        ("Зовнішній штраф (1 обм., c=10)", rows_c10, False),
        ("Рівність h(x) = 0 (c=10)", rows_eq, False),
        ("Лог-бар'єр (1 обм., mu=10->0.01)", rows_bar, True),
        ("Два обмеження (g1, g2)", rows_2c, False),
        ("Коло, старт (5; -6)", rows_c_p, False),
        ("Коло, старт (-5; 6)", rows_c_m, False),
    ]
    for name, r_list, is_bar in table_items:
        lr = r_list[-1]
        viol_str = f"{lr['gs'][0]:<10.6f}" if is_bar else f"{lr['max_viol']:<10.6f}"
        lam_str = ", ".join(f"{lv:.2f}" for lv in lr["lams"])
        print(
            f"{name:<32} | {len(r_list):<5} | {lr['nf_tot']:<6} | {lr['ng_tot']:<6} | "
            f"({lr['x'][0]:>8.4f}; {lr['x'][1]:>8.4f}) | {viol_str} | {lr['F']:<9.4f} | {lam_str}"
        )
    print("=" * 118)